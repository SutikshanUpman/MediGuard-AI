"""
MediGuard-AI — Unified FastAPI (OpenEnv REST) + Slim Gradio Demo.

Supports Rule-Based, RL Agent (clean PyTorch PPO checkpoints), Groq LLM
(pure-Python httpx, paced for free tier), and Manual modes.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import gradio as gr
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from agents.baseline import baseline_agent, triage_baseline
from agents.llm_agent import LLMAgent
from mediguard.config import (
    ACTION_LABELS,
    ACTIVITY_NAMES,
    DEFAULT_SEED,
    DET_BORDERLINE_WEIGHT,
    DET_DELAY_WINDOW,
    DET_EMERGENCY_WEIGHT,
    EPISODE_LENGTH,
    TASKS,
    TRIAGE_F1_WEIGHT,
    TRIAGE_NDCG_WEIGHT,
    TRIAGE_RESP_WEIGHT,
    denormalize_vital,
)
from mediguard.env import MediGuardEnv
from mediguard.gym_wrapper import MediGuardGymEnv

load_dotenv()

ACTION_EMOJI = {0: "😴", 1: "🔍", 2: "🚨"}

# Thread-safe shared episode state for REST & Gradio callbacks.
_state_lock = threading.Lock()
_env: Optional[Union[MediGuardEnv, MediGuardGymEnv]] = None
_current_task: str = "suppression"
_current_mode: str = "Rule-Based"
_step_count: int = 0
_total_reward: float = 0.0
_episode_log: List[str] = []
_recent_actions: List[Tuple[Any, float]] = []
_last_obs: Optional[Any] = None
_last_dict_obs: Optional[Any] = None
_rl_cache: Dict[str, Any] = {}
_llm_agent: Optional[LLMAgent] = None


def _has_groq_key() -> bool:
    return bool(os.getenv("GROQ_API_KEY") or os.getenv("API_KEY"))


def _available_modes() -> List[str]:
    modes = ["Rule-Based"]
    if any(Path("models").glob("*/seed_*/best.pt")):
        modes.append("RL Agent")
    if _has_groq_key():
        modes.append("Groq LLM")
    modes.append("Manual")
    return modes


def _get_rl_agent(task: str):
    if task in _rl_cache:
        return _rl_cache[task]
    from eval import _load_best_rl_agent

    agent, ckpt_path = _load_best_rl_agent(task)
    _rl_cache[task] = (agent, ckpt_path)
    return _rl_cache[task]


def _get_llm_agent(task: str) -> LLMAgent:
    global _llm_agent
    interval = 7.0 if task == "triage" else 6.5
    if _llm_agent is None:
        _llm_agent = LLMAgent(provider="groq", min_interval=interval)
    else:
        _llm_agent.min_interval = interval
    return _llm_agent


# ------------------------------------------------------------------ #
# Formatting helpers (single source of truth via mediguard.config)   #
# ------------------------------------------------------------------ #


def _risk_tag(delta: float, spo2: float, temp: float) -> str:
    if delta > 0.35 or spo2 < 0.45 or temp > 0.72:
        return "[CRITICAL]"
    if delta > 0.16 or spo2 < 0.65 or temp > 0.55:
        return "[BORDERLINE]"
    return "[STABLE]"


def _fmt_single(obs: Dict[str, Any]) -> str:
    hr = denormalize_vital("heart_rate", obs.get("heart_rate", 0.0))
    spo2 = denormalize_vital("spo2", obs.get("spo2", 0.0))
    sbp = denormalize_vital("systolic_bp", obs.get("systolic_bp", 0.0))
    dbp = denormalize_vital("diastolic_bp", obs.get("diastolic_bp", 0.0))
    temp = denormalize_vital("temperature", obs.get("temperature", 0.0))
    rr = denormalize_vital("respiratory_rate", obs.get("respiratory_rate", 0.0))
    delta = float(obs.get("baseline_delta", 0.0))
    hours = float(obs.get("hours_observed", 0.0))
    act = ACTIVITY_NAMES.get(int(obs.get("activity", 0)), "unknown").title()
    risk = _risk_tag(delta, float(obs.get("spo2", 1.0)), float(obs.get("temperature", 0.0)))

    return "\n".join(
        [
            "  PATIENT VITALS",
            "  " + "─" * 40,
            f"  Heart Rate        {hr:5.0f} bpm",
            f"  SpO2              {spo2:5.1f} %",
            f"  Blood Pressure    {sbp:3.0f}/{dbp:2.0f} mmHg",
            f"  Temperature       {temp:5.1f} C",
            f"  Resp Rate         {rr:5.0f} /min",
            "  " + "─" * 40,
            f"  Baseline Delta    {delta:.3f} (causal median)",
            f"  Time Observed     {hours:.1f} h",
            f"  Activity          {act}",
            "  " + "─" * 40,
            f"  Status            {risk}",
        ]
    )


def _fmt_triage(obs_list: List[Dict[str, Any]]) -> str:
    lines = ["  4-PATIENT TRIAGE BOARD", "  " + "─" * 42]
    for i, obs in enumerate(obs_list):
        hr = denormalize_vital("heart_rate", obs.get("heart_rate", 0.0))
        spo2 = denormalize_vital("spo2", obs.get("spo2", 0.0))
        temp = denormalize_vital("temperature", obs.get("temperature", 0.0))
        delta = float(obs.get("baseline_delta", 0.0))
        act = ACTIVITY_NAMES.get(int(obs.get("activity", 0)), "unknown").title()
        risk = _risk_tag(delta, float(obs.get("spo2", 1.0)), float(obs.get("temperature", 0.0)))
        lines.extend(
            [
                f"  Patient {i}  {risk}",
                f"    HR {hr:3.0f} bpm  SpO2 {spo2:4.1f}%  Temp {temp:4.1f}C  Delta {delta:.3f}",
                f"    Activity: {act}",
                "  " + "─" * 40,
            ]
        )
    return "\n".join(lines)


def _parse_action(action_raw: Any, task: str) -> Union[int, List[int]]:
    if task == "triage":
        if isinstance(action_raw, list):
            parsed = [max(0, min(2, int(a))) for a in action_raw]
        elif isinstance(action_raw, str) and "," in action_raw:
            parsed = [max(0, min(2, int(a.strip()))) for a in action_raw.split(",")]
        elif isinstance(action_raw, (int, float)):
            parsed = [max(0, min(2, int(action_raw)))] * 4
        else:
            parsed = [1, 1, 1, 1]
        while len(parsed) < 4:
            parsed.append(0)
        return parsed[:4]

    if isinstance(action_raw, list) and action_raw:
        return max(0, min(2, int(action_raw[0])))
    if isinstance(action_raw, str):
        return max(0, min(2, int(action_raw.strip()[0])))
    return max(0, min(2, int(action_raw)))


def _core_env(env: Union[MediGuardEnv, MediGuardGymEnv]) -> MediGuardEnv:
    return env._env if isinstance(env, MediGuardGymEnv) else env  # noqa: SLF001


# ------------------------------------------------------------------ #
# Gradio callbacks                                                   #
# ------------------------------------------------------------------ #


def demo_reset(task: str, seed: float, agent_mode: str):
    global _env, _current_task, _current_mode, _step_count, _total_reward
    global _episode_log, _recent_actions, _last_obs, _last_dict_obs

    with _state_lock:
        _current_task = task
        _current_mode = agent_mode
        _step_count = 0
        _total_reward = 0.0
        _recent_actions = []
        randomize = int(seed) != DEFAULT_SEED

        if agent_mode == "RL Agent":
            gym_env = MediGuardGymEnv(task=task, seed=int(seed), randomize=randomize)
            vec_obs, _ = gym_env.reset(seed=int(seed))
            _env = gym_env
            _last_obs = vec_obs
            core = _core_env(gym_env)
            _last_dict_obs = [
                tr._last_summary for tr in core._trackers  # noqa: SLF001
            ]
            # Build clean dict obs view from core tracker snapshots.
            _last_dict_obs = _summaries_to_display_obs(core.get_feature_summary(), task)
        else:
            raw_env = MediGuardEnv(task=task, seed=int(seed), randomize=randomize)
            obs = raw_env.reset(seed=int(seed))
            _env = raw_env
            _last_obs = obs
            _last_dict_obs = obs

        _episode_log = [f"[RESET] task={task} seed={int(seed)} agent={agent_mode}"]
        display_obs = _last_dict_obs

    obs_display = _fmt_triage(display_obs) if isinstance(display_obs, list) else _fmt_single(display_obs)
    manual = agent_mode == "Manual"
    is_triage = task == "triage"
    return (
        f"READY  {task.upper()}  seed={int(seed)}  agent={agent_mode}",
        obs_display,
        "—",
        "—",
        "—",
        f"0 / {EPISODE_LENGTH}",
        "\n".join(_episode_log),
        gr.update(interactive=True),
        gr.update(visible=manual and not is_triage),
        gr.update(visible=manual and is_triage),
    )


def _summaries_to_display_obs(summary: Any, task: str) -> Any:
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

    if task == "triage":
        return [_one(item) for item in summary]
    return _one(summary)


def _choose_action(
    env: Union[MediGuardEnv, MediGuardGymEnv],
    obs: Any,
    task: str,
    agent_mode: str,
    action_radio: str,
    triage_txt: str,
) -> Tuple[Union[int, List[int]], str]:
    core = _core_env(env)
    summaries = core.get_feature_summary()

    if agent_mode == "Manual":
        raw = triage_txt if task == "triage" else (action_radio or "1")
        try:
            return _parse_action(raw, task), "USER"
        except Exception:
            return ([0, 0, 0, 0] if task == "triage" else 1), "USER"

    if agent_mode == "RL Agent":
        try:
            rl_agent, ckpt_path = _get_rl_agent(task)
            act, probs = rl_agent.act(obs, deterministic=True)
            if task == "triage":
                tag = f"RL({Path(ckpt_path).parent.name})"
            else:
                tag = f"RL p={probs[act]:.2f}"
            return act, tag
        except Exception as exc:
            fallback = triage_baseline(_last_dict_obs, summaries) if task == "triage" else baseline_agent(_last_dict_obs, summaries)
            return fallback, f"RL-ERR({type(exc).__name__})"

    if agent_mode == "Groq LLM" and _has_groq_key():
        try:
            llm = _get_llm_agent(task)
            act, reason = llm.act(task, summaries, _recent_actions)
            return act, f"LLM: {reason}"
        except Exception as exc:
            fallback = triage_baseline(_last_dict_obs, summaries) if task == "triage" else baseline_agent(_last_dict_obs, summaries)
            return fallback, f"LLM-ERR({type(exc).__name__})"

    if task == "triage":
        return triage_baseline(_last_dict_obs, summaries if isinstance(summaries, list) else None), "RULE"
    return baseline_agent(_last_dict_obs, summaries if isinstance(summaries, dict) else None), "RULE"


def demo_step(action_radio: str, triage_txt: str, agent_mode: str):
    global _step_count, _total_reward, _last_obs, _last_dict_obs

    with _state_lock:
        if _env is None or _last_obs is None:
            return (
                "Reset the environment first!",
                "",
                "—",
                "—",
                "—",
                f"0 / {EPISODE_LENGTH}",
                "",
                gr.update(interactive=False),
                gr.update(),
                gr.update(),
            )
        task = _current_task
        mode = _current_mode if _env is not None else agent_mode
        action, tag = _choose_action(_env, _last_obs, task, mode, action_radio, triage_txt)
        core = _core_env(_env)

        if isinstance(_env, MediGuardGymEnv):
            obs_next, reward, terminated, _truncated, _info = _env.step(action)
            done = terminated
            dict_obs = _summaries_to_display_obs(core.get_feature_summary(), task)
        else:
            obs_next, reward, done, _info = _env.step(action)
            dict_obs = obs_next

        _step_count += 1
        _total_reward += reward
        _last_obs = obs_next
        _last_dict_obs = dict_obs
        _recent_actions.append((action, round(reward, 2)))
        if len(_recent_actions) > 3:
            del _recent_actions[:-3]

        mean_r = _total_reward / _step_count
        metrics = core.get_task_metrics() if done else None

    if isinstance(action, list):
        act_str = " ".join(f"P{i}:{ACTION_EMOJI[a]}{ACTION_LABELS[a]}" for i, a in enumerate(action))
    else:
        act_str = f"{ACTION_EMOJI[action]} {ACTION_LABELS[action]}"

    _episode_log.append(f"[{_step_count:02d}] {tag} | {act_str} | R={reward:.3f}")
    if len(_episode_log) > 200:
        del _episode_log[:-200]

    obs_display = _fmt_triage(dict_obs) if isinstance(dict_obs, list) else _fmt_single(dict_obs)
    manual = mode == "Manual"
    is_triage = task == "triage"

    if done and metrics is not None:
        score = float(metrics["score"])
        _episode_log.append(f"{'=' * 40}\nFINAL SCORE: {score:.4f} | MEAN REWARD: {mean_r:.4f}")
        status = f"COMPLETE  Score={score:.4f}  MeanR={mean_r:.3f}"
        next_enabled = False
    else:
        status = f"Step {_step_count}/{EPISODE_LENGTH}  R={reward:.3f}  MeanR={mean_r:.3f}"
        next_enabled = True

    return (
        status,
        obs_display,
        act_str,
        f"{reward:.3f}",
        f"{mean_r:.3f}",
        f"{_step_count} / {EPISODE_LENGTH}",
        "\n".join(_episode_log[-80:]),
        gr.update(interactive=next_enabled),
        gr.update(visible=manual and not is_triage),
        gr.update(visible=manual and is_triage),
    )


def _toggle_manual(agent_mode: str, task: str):
    manual = agent_mode == "Manual"
    is_triage = task == "triage"
    return gr.update(visible=manual and not is_triage), gr.update(visible=manual and is_triage)


# ------------------------------------------------------------------ #
# Gradio UI (slim light-mode layout)                                 #
# ------------------------------------------------------------------ #

_SCORING_MD = f"""
### Task Scoring (Single Source of Truth)
- **Suppression (Easy):** F1 of sensitivity and specificity (`IGNORE` optimal on `STABLE`, `VERIFY` optimal on `BORDERLINE`, `ALERT` optimal on `EMERGENCY`).
- **Deterioration (Medium):** `{DET_BORDERLINE_WEIGHT:.2f} × early_detect (VERIFY/ALERT ≥ borderline onset)` + `{DET_EMERGENCY_WEIGHT:.2f} × escalate (ALERT ≥ emergency onset)`, window `{DET_DELAY_WINDOW}` steps, minus false-alarm penalty (`>8%` false `ALERT`s on `STABLE`).
- **Triage (Hard):** `{TRIAGE_NDCG_WEIGHT:.2f} × tie-aware NDCG@4` + `{TRIAGE_F1_WEIGHT:.2f} × ALERT-F1` + `{TRIAGE_RESP_WEIGHT:.2f} × responsiveness` − concentration/hesitation penalties.
"""


def _build_gradio() -> gr.Blocks:
    modes = _available_modes()
    default_mode = "RL Agent" if "RL Agent" in modes else "Rule-Based"
    with gr.Blocks(title="MediGuard-AI — ICU Monitoring") as demo:
        gr.Markdown("# 🏥 MediGuard-AI\nContext-aware ICU patient monitoring — OpenEnv RL environment")

        with gr.Row():
            metric_step = gr.Textbox(value=f"0 / {EPISODE_LENGTH}", label="Step", interactive=False)
            metric_reward = gr.Textbox(value="—", label="Last Reward", interactive=False)
            metric_mean = gr.Textbox(value="—", label="Mean Reward", interactive=False)
            metric_action = gr.Textbox(value="—", label="Last Action", interactive=False)

        status_out = gr.Textbox(
            label="Status",
            value="Select a task and click Reset Environment.",
            interactive=False,
        )

        with gr.Row():
            with gr.Column(scale=1, min_width=260):
                task_dd = gr.Dropdown(choices=list(TASKS), value="suppression", label="Task")
                seed_num = gr.Number(value=DEFAULT_SEED, label="Seed", precision=0)
                agent_radio = gr.Radio(
                    choices=modes,
                    value=default_mode,
                    label="Agent Mode",
                    info="Groq LLM uses paced free-tier API calls (requires GROQ_API_KEY in .env).",
                )
                reset_btn = gr.Button("Reset Environment", variant="primary")

                with gr.Column(visible=False) as single_action_row:
                    action_radio = gr.Radio(
                        choices=["0 — IGNORE", "1 — VERIFY", "2 — ALERT"],
                        value="1 — VERIFY",
                        label="Single-Patient Action",
                    )
                with gr.Column(visible=False) as triage_action_row:
                    triage_txt = gr.Textbox(
                        value="1,0,2,0",
                        label="Triage Actions [P0, P1, P2, P3]",
                        info="0=IGNORE  1=VERIFY  2=ALERT",
                    )

                step_btn = gr.Button("Next Step", variant="secondary", interactive=False)

            with gr.Column(scale=2):
                obs_out = gr.Textbox(label="Patient Monitor", lines=16, interactive=False)
                log_out = gr.Textbox(label="Episode Log", lines=10, interactive=False)

        with gr.Accordion("Scoring & Environment Spec", open=False):
            gr.Markdown(_SCORING_MD)

        outputs = [
            status_out,
            obs_out,
            metric_action,
            metric_reward,
            metric_mean,
            metric_step,
            log_out,
            step_btn,
            single_action_row,
            triage_action_row,
        ]
        reset_btn.click(demo_reset, [task_dd, seed_num, agent_radio], outputs)
        step_btn.click(demo_step, [action_radio, triage_txt, agent_radio], outputs)
        agent_radio.change(_toggle_manual, [agent_radio, task_dd], [single_action_row, triage_action_row])
        task_dd.change(_toggle_manual, [agent_radio, task_dd], [single_action_row, triage_action_row])

    return demo


# ------------------------------------------------------------------ #
# FastAPI app — OpenEnv REST endpoints + mounted Gradio UI           #
# ------------------------------------------------------------------ #

app = FastAPI(title="MediGuard-AI")


@app.post("/reset")
async def api_reset(request: Request):
    global _env, _current_task, _current_mode, _step_count, _total_reward
    global _episode_log, _last_obs, _last_dict_obs, _recent_actions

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
        raw_env = MediGuardEnv(task=task, seed=seed, randomize=randomize)
        obs = raw_env.reset(seed=seed)
        _env = raw_env
        _current_task = task
        _current_mode = "REST"
        _step_count = 0
        _total_reward = 0.0
        _episode_log = []
        _recent_actions = []
        _last_obs = obs
        _last_dict_obs = obs

    return JSONResponse({"observation": obs, "info": {"task": task, "seed": seed}})


@app.post("/step")
async def api_step(request: Request):
    global _step_count, _total_reward, _last_obs, _last_dict_obs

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
        _total_reward += reward
        _last_obs = obs_next
        _last_dict_obs = obs_next

    return JSONResponse(
        {
            "observation": obs_next,
            "reward": reward,
            "done": done,
            "info": info,
        }
    )


@app.get("/state")
async def api_state():
    with _state_lock:
        if _env is None:
            return JSONResponse({"error": "call /reset first"}, status_code=400)
        return JSONResponse(_core_env(_env).state())


@app.get("/health")
async def api_health():
    return JSONResponse(
        {
            "status": "ok",
            "task": _current_task,
            "groq_key_present": _has_groq_key(),
            "rl_checkpoints_present": bool(list(Path("models").glob("*/seed_*/best.pt"))),
        }
    )


@app.get("/score")
async def api_score():
    with _state_lock:
        if _env is None:
            return JSONResponse({"error": "call /reset first"}, status_code=400)
        task = _current_task
        metrics = _core_env(_env).get_task_metrics()
    scores = {t: (float(metrics["score"]) if t == task else None) for t in TASKS}
    return JSONResponse({"scores": scores, "task": task, "metrics": metrics})


gradio_app = _build_gradio()
gr.mount_gradio_app(app, gradio_app, path="/")


def main() -> None:
    port = int(os.getenv("PORT", 7860))
    is_hf = os.getenv("SPACE_ID") or os.getenv("HF_SPACE_ID") or os.getenv("SYSTEM_SPACES")
    host = "0.0.0.0" if is_hf else "127.0.0.1"
    print(f"[STARTUP] MediGuard-AI starting on {host}:{port}", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
