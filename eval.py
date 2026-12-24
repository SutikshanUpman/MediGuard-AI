"""Unified, resumable evaluator for Baseline, Trained PPO, and Groq LLM agents."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from agents.baseline import baseline_agent, triage_baseline
from agents.llm_agent import LLMAgent
from mediguard.config import DEFAULT_SEED, EPISODE_LENGTH, TASKS
from mediguard.env import MediGuardEnv


def _load_best_rl_agent(task: str, models_dir: Path = Path("models")):
    """
    Load the best clean PPO checkpoint for ``task``.

    For ``deterioration``, ranks seeds using the promoted ``last.pt`` reward
    records in ``deterioration_last_eval.json`` (avoiding early VERIFY-spam
    checkpoints); for other tasks, uses ``best_val_reward`` from ``reports/ppo``.
    """
    from agents.rl_agent import RLPolicyAgent, resolve_checkpoint

    reports_dir = Path("reports") / "ppo"
    candidates = sorted(models_dir.glob(f"{task}/seed_*/best.pt"))
    if not candidates:
        remote_ckpt = resolve_checkpoint(task, models_dir=models_dir)
        if remote_ckpt is None:
            raise FileNotFoundError(
                f"No PPO checkpoint found under {models_dir / task} "
                "(set MEDIGUARD_HF_MODEL_REPO to fetch weights from Hugging Face Hub)."
            )
        return RLPolicyAgent(remote_ckpt, device="cpu"), str(remote_ckpt)

    # Prefer the seed with highest clean validation reward in reports/ppo if available.
    best_ckpt = candidates[0]
    best_metric = -1e9
    for ckpt in candidates:
        seed_name = ckpt.parent.name  # seed_0
        rep_path = reports_dir / f"{task}_{seed_name}.json"
        if task == "deterioration":
            last_eval_path = reports_dir / "deterioration_last_eval.json"
            if last_eval_path.exists():
                seed_num = int(seed_name.split("_")[1])
                for row in json.loads(last_eval_path.read_text(encoding="utf-8")):
                    if row["seed"] == seed_num and row["last_pt"]["test50_reward"] > best_metric:
                        best_metric = float(row["last_pt"]["test50_reward"])
                        best_ckpt = ckpt
                continue
        if rep_path.exists():
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            metric = float(rep.get("best_val_reward", rep.get("best_val_score", 0.0)))
            if metric > best_metric:
                best_metric = metric
                best_ckpt = ckpt

    return RLPolicyAgent(best_ckpt, device="cpu"), str(best_ckpt)


def _run_baseline_episode(task: str, seed: int, randomize: bool, steps: int) -> Dict[str, Any]:
    env = MediGuardEnv(task=task, seed=seed, randomize=randomize)
    obs = env.reset(seed=seed)
    total_r = 0.0
    n = min(steps, EPISODE_LENGTH)
    t0 = time.perf_counter()
    for _ in range(n):
        summary = env.get_feature_summary()
        act = triage_baseline(obs, summary) if task == "triage" else baseline_agent(obs, summary)
        obs, r, done, _ = env.step(act)
        total_r += r
        if done:
            break
    metrics = env.get_task_metrics()
    return {
        "agent": "baseline",
        "task": task,
        "seed": seed,
        "randomize": randomize,
        "steps": n,
        "mean_reward": total_r / max(1, n),
        "score": float(metrics["score"]),
        "metrics": metrics,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def _run_rl_episode(task: str, seed: int, randomize: bool, steps: int) -> Dict[str, Any]:
    from mediguard.gym_wrapper import MediGuardGymEnv

    agent, ckpt_path = _load_best_rl_agent(task)
    env = MediGuardGymEnv(task=task, seed=seed, randomize=randomize)
    obs, _ = env.reset(seed=seed)
    total_r = 0.0
    n = min(steps, EPISODE_LENGTH)
    t0 = time.perf_counter()
    for _ in range(n):
        act, _ = agent.act(obs, deterministic=True)
        obs, r, terminated, truncated, _ = env.step(act)
        total_r += r
        if terminated or truncated:
            break
    metrics = env.get_task_metrics()
    return {
        "agent": "ppo",
        "checkpoint": ckpt_path,
        "task": task,
        "seed": seed,
        "randomize": randomize,
        "steps": n,
        "mean_reward": total_r / max(1, n),
        "score": float(metrics["score"]),
        "metrics": metrics,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def _run_llm_episode(
    task: str,
    seed: int,
    randomize: bool,
    steps: int,
    provider: str,
    model: Optional[str],
    base_url: Optional[str],
    min_interval: float,
    no_fallback: bool,
    client: Any = None,
) -> Dict[str, Any]:
    llm = LLMAgent(
        provider=provider,
        model=model,
        base_url=base_url,
        min_interval=min_interval,
        client=client,
    )
    if not llm.has_api_key:
        raise RuntimeError(
            f"No API key found for provider '{provider}'. Set GROQ_API_KEY in .env or environment."
        )

    env = MediGuardEnv(task=task, seed=seed, randomize=randomize)
    obs = env.reset(seed=seed)
    n = min(steps, EPISODE_LENGTH)
    total_r = 0.0
    fallback_steps = 0
    recent_actions: List[Any] = []
    t0 = time.perf_counter()

    print(
        f"[START] task={task} seed={seed} randomize={randomize} steps={n} "
        f"provider={llm.provider} model={llm.model} min_interval={min_interval}s",
        flush=True,
    )

    try:
        for step_idx in range(1, n + 1):
            summary = env.get_feature_summary()
            reasoning = ""
            try:
                action, reasoning = llm.act(task, summary, recent_actions)
            except Exception as exc:
                if no_fallback:
                    raise RuntimeError(
                        f"LLM failed at {task} seed={seed} step={step_idx}/{n} (--no-fallback): {exc}"
                    ) from exc
                fallback_steps += 1
                action = triage_baseline(obs, summary) if task == "triage" else baseline_agent(obs, summary)
                reasoning = f"fallback:{type(exc).__name__}"

            obs, r, done, _ = env.step(action)
            total_r += r
            recent_actions.append(action)
            if len(recent_actions) > 3:
                recent_actions = recent_actions[-3:]

            print(
                f"[STEP] step={step_idx:02d}/{n} action={action} r={r:.3f} "
                f"lat={llm.latencies_ms[-1] if llm.latencies_ms else 0:.0f}ms "
                f"tok={llm.total_tokens} err={fallback_steps} reason=\"{reasoning}\"",
                flush=True,
            )
            if done:
                break
    finally:
        llm.close()

    metrics = env.get_task_metrics()
    stats = llm.get_stats()
    result = {
        "agent": "llm",
        "task": task,
        "seed": seed,
        "randomize": randomize,
        "steps": n,
        "mean_reward": total_r / max(1, n),
        "score": float(metrics["score"]),
        "metrics": metrics,
        "fallback_steps": fallback_steps,
        "llm_stats": stats,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[END] task={task} seed={seed} steps={n} score={result['score']:.4f} "
        f"mean_r={result['mean_reward']:.4f} calls={stats['calls']} "
        f"tokens={stats['total_tokens']} avg_lat={stats['avg_latency_ms']}ms "
        f"fallbacks={fallback_steps} retries={stats['rate_limit_retries']}",
        flush=True,
    )
    return result


def merge_eval_result(output_path: Path, entry: Dict[str, Any]) -> None:
    """Incrementally merge a single run entry into ``output_path`` JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        data = json.loads(output_path.read_text(encoding="utf-8"))
    else:
        data = {"results": {}}

    task = entry["task"]
    seed_key = str(entry["seed"])
    agent = entry["agent"]
    data.setdefault("results", {}).setdefault(task, {}).setdefault(seed_key, {})[agent] = entry
    output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Baseline, PPO, and LLM agents.")
    parser.add_argument("--agent", choices=("baseline", "ppo", "llm", "all"), default="llm")
    parser.add_argument("--provider", choices=("groq", "ollama", "openai"), default="groq")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--tasks", default="suppression")
    parser.add_argument("--seeds", default="30000")
    parser.add_argument("--steps", type=int, default=EPISODE_LENGTH)
    parser.add_argument("--min-interval", type=float, default=None)
    parser.add_argument("--no-fallback", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--output", default="reports/llm_eval.json")
    args = parser.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    agents = ["baseline", "ppo", "llm"] if args.agent == "all" else [args.agent]
    out_path = Path(args.output)
    is_partial = args.steps < EPISODE_LENGTH

    for task in tasks:
        if task not in TASKS:
            raise ValueError(f"Unknown task: {task}")
        interval = args.min_interval if args.min_interval is not None else (7.0 if task == "triage" else 6.5)
        for seed in seeds:
            randomize = False if (args.deterministic or seed == DEFAULT_SEED) else True
            for ag in agents:
                if ag == "baseline":
                    res = _run_baseline_episode(task, seed, randomize, args.steps)
                elif ag == "ppo":
                    res = _run_rl_episode(task, seed, randomize, args.steps)
                else:
                    res = _run_llm_episode(
                        task=task,
                        seed=seed,
                        randomize=randomize,
                        steps=args.steps,
                        provider=args.provider,
                        model=args.model,
                        base_url=args.base_url,
                        min_interval=interval,
                        no_fallback=args.no_fallback,
                    )
                print(
                    f"[SUMMARY] task={task} seed={seed} agent={ag} "
                    f"score={res['score']:.4f} mean_r={res['mean_reward']:.4f} "
                    f"steps={res['steps']} elapsed={res['elapsed_s']}s",
                    flush=True,
                )
                # Keep partial smoke runs from clobbering full 60-step records in llm_eval.json.
                if not is_partial:
                    merge_eval_result(out_path, res)
                else:
                    smoke_path = Path("reports") / "llm_smoke.json"
                    merge_eval_result(smoke_path, res)


if __name__ == "__main__":
    main()
