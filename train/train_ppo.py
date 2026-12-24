"""Clean vectorized PPO trainer for MediGuard-AI (frame-stacked MLP & DeepSets)."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from agents.rl_agent import build_model_from_config, evaluate_policy_on_seeds
from mediguard.config import (
    DEFAULT_SEED,
    NUM_ACTIONS,
    NUM_TRIAGE_PATIENTS,
    TASKS,
    TEST_SEEDS,
    TRAIN_SEED_RANGE,
    VAL_SEEDS,
)
from mediguard.gym_wrapper import FRAME_STACK, PATIENT_OBS_DIM, MediGuardGymEnv


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _SyncVecEnv:
    """Lightweight synchronous vectorized env (zero Windows spawn overhead)."""

    def __init__(self, task: str, num_envs: int, base_seed: int, frame_stack: int) -> None:
        self.task = task
        self.num_envs = num_envs
        self.is_triage = task == "triage"
        self.seed_lo, self.seed_hi = TRAIN_SEED_RANGE
        self._rng = np.random.default_rng(base_seed)
        self.envs = [
            MediGuardGymEnv(
                task=task,
                seed=int(self._rng.integers(self.seed_lo, self.seed_hi)),
                randomize=True,
                frame_stack=frame_stack,
            )
            for _ in range(num_envs)
        ]

    def reset(self) -> np.ndarray:
        obs = [
            env.reset(seed=int(self._rng.integers(self.seed_lo, self.seed_hi)))[0]
            for env in self.envs
        ]
        return np.stack(obs, axis=0)

    def step(self, actions: np.ndarray):
        next_obs = []
        rewards = np.empty(self.num_envs, dtype=np.float32)
        dones = np.empty(self.num_envs, dtype=np.float32)
        ep_metrics: List[Dict] = []

        for i, env in enumerate(self.envs):
            obs, r, terminated, truncated, info = env.step(actions[i])
            done = terminated or truncated
            rewards[i] = r
            dones[i] = 1.0 if done else 0.0
            if done:
                ep_metrics.append(info["metrics"])
                obs, _ = env.reset(seed=int(self._rng.integers(self.seed_lo, self.seed_hi)))
            next_obs.append(obs)

        return np.stack(next_obs, axis=0), rewards, dones, ep_metrics


def train_ppo_run(
    task: str,
    seed: int = 0,
    total_updates: int = 120,
    num_envs: int = 32,
    rollout_steps: int = 120,
    epochs: int = 4,
    minibatch_size: int = 256,
    lr: float = 3e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef_start: float = 0.02,
    ent_coef_end: float = 0.002,
    max_grad_norm: float = 0.5,
    hidden_dim: int = 128,
    frame_stack: int = FRAME_STACK,
    eval_every: int = 10,
    device_str: str = "auto",
    models_dir: str = "models",
    reports_dir: str = "reports",
) -> Dict:
    _set_seed(seed)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str
    )

    is_triage = task == "triage"
    obs_dim = frame_stack * 18 + 5
    model_cfg = {
        "task": task,
        "obs_dim": obs_dim,
        "num_actions": NUM_ACTIONS,
        "hidden_dim": 96 if (is_triage and hidden_dim == 128) else hidden_dim,
        "frame_stack": frame_stack,
        "seed": seed,
    }
    model = build_model_from_config(model_cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    vec_env = _SyncVecEnv(task=task, num_envs=num_envs, base_seed=seed * 1000 + 7, frame_stack=frame_stack)
    obs_shape = (NUM_TRIAGE_PATIENTS, obs_dim) if is_triage else (obs_dim,)
    act_shape = (NUM_TRIAGE_PATIENTS,) if is_triage else ()

    obs_buf = torch.zeros((rollout_steps, num_envs, *obs_shape), dtype=torch.float32, device=device)
    act_buf = torch.zeros((rollout_steps, num_envs, *act_shape), dtype=torch.long, device=device)
    logp_buf = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
    rew_buf = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
    done_buf = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
    val_buf = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)

    next_obs_np = vec_env.reset()
    next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
    next_done = torch.zeros(num_envs, dtype=torch.float32, device=device)

    run_dir = Path(models_dir) / task / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = Path(reports_dir) / "ppo"
    rep_dir.mkdir(parents=True, exist_ok=True)

    batch_size = rollout_steps * num_envs
    best_val_score = -1.0
    best_val_reward = -1.0
    history: List[Dict] = []
    start_time = time.time()

    print(
        f"[TRAIN] task={task} seed={seed} device={device} "
        f"updates={total_updates} steps_per_update={batch_size} "
        f"total_steps={total_updates * batch_size}",
        flush=True,
    )

    for update in range(1, total_updates + 1):
        frac = 1.0 - (update - 1.0) / max(1, total_updates)
        cur_lr = lr * max(0.1, frac)
        cur_ent = ent_coef_end + (ent_coef_start - ent_coef_end) * frac
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        ep_scores: List[float] = []
        ep_rewards_step: List[float] = []

        model.eval()
        for t in range(rollout_steps):
            obs_buf[t] = next_obs
            done_buf[t] = next_done
            with torch.no_grad():
                action, logp, _, value = model.get_action_and_value(next_obs)
            act_buf[t] = action
            logp_buf[t] = logp
            val_buf[t] = value

            obs_np, r_np, d_np, ep_metrics = vec_env.step(action.cpu().numpy())
            rew_buf[t] = torch.as_tensor(r_np, dtype=torch.float32, device=device)
            ep_rewards_step.append(float(r_np.mean()))
            for m in ep_metrics:
                ep_scores.append(float(m["score"]))

            next_obs = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
            next_done = torch.as_tensor(d_np, dtype=torch.float32, device=device)

        with torch.no_grad():
            _, next_value = model(next_obs)
            adv_buf = torch.zeros_like(rew_buf)
            last_gae = torch.zeros(num_envs, dtype=torch.float32, device=device)
            for t in reversed(range(rollout_steps)):
                if t == rollout_steps - 1:
                    next_non_term = 1.0 - next_done
                    next_val = next_value
                else:
                    next_non_term = 1.0 - done_buf[t + 1]
                    next_val = val_buf[t + 1]
                delta = rew_buf[t] + gamma * next_val * next_non_term - val_buf[t]
                last_gae = delta + gamma * gae_lambda * next_non_term * last_gae
                adv_buf[t] = last_gae
            ret_buf = adv_buf + val_buf

        b_obs = obs_buf.reshape(batch_size, *obs_shape)
        b_act = act_buf.reshape(batch_size, *act_shape)
        b_logp = logp_buf.reshape(batch_size)
        b_adv = adv_buf.reshape(batch_size)
        b_ret = ret_buf.reshape(batch_size)

        model.train()
        pg_losses: List[float] = []
        vf_losses: List[float] = []
        ent_losses: List[float] = []
        for _ in range(epochs):
            perm = torch.randperm(batch_size, device=device)
            for start in range(0, batch_size, minibatch_size):
                idx = perm[start : start + minibatch_size]
                _, new_logp, entropy, new_value = model.get_action_and_value(b_obs[idx], b_act[idx])
                log_ratio = new_logp - b_logp[idx]
                ratio = log_ratio.exp()

                mb_adv = b_adv[idx]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                vf_loss = 0.5 * ((new_value - b_ret[idx]) ** 2).mean()
                ent_loss = entropy.mean()

                loss = pg_loss - cur_ent * ent_loss + vf_coef * vf_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                vf_losses.append(float(vf_loss.item()))
                ent_losses.append(float(ent_loss.item()))

        env_steps = update * batch_size
        if update == 1 or update % eval_every == 0 or update == total_updates:
            val_res = evaluate_policy_on_seeds(
                model=model,
                task=task,
                seeds=VAL_SEEDS,
                randomize=True,
                device=device,
                frame_stack=frame_stack,
            )
            entry = {
                "update": update,
                "env_steps": env_steps,
                "train_step_reward": float(np.mean(ep_rewards_step)),
                "train_ep_score": float(np.mean(ep_scores)) if ep_scores else None,
                "val_score_mean": val_res["score_mean"],
                "val_score_std": val_res["score_std"],
                "val_reward_mean": val_res["reward_mean"],
                "pg_loss": float(np.mean(pg_losses)),
                "vf_loss": float(np.mean(vf_losses)),
                "entropy": float(np.mean(ent_losses)),
                "elapsed_s": round(time.time() - start_time, 1),
            }
            for key in (
                "sensitivity_mean",
                "specificity_mean",
                "borderline_detect_mean",
                "emergency_escalate_mean",
                "false_alarm_rate_mean",
                "ndcg_mean",
                "f1_mean",
                "responsiveness_mean",
                "hesitation_penalty_mean",
            ):
                if key in val_res:
                    entry[f"val_{key}"] = val_res[key]
            history.append(entry)

            # Select best checkpoint by validation mean reward (tie-break by grader
            # score) so early noisy checkpoints cannot game grader blind spots
            # (e.g., VERIFY-spamming on STABLE steps in Task 2).
            improved = (val_res["reward_mean"] > best_val_reward + 1e-6) or (
                abs(val_res["reward_mean"] - best_val_reward) <= 1e-6
                and val_res["score_mean"] > best_val_score
            )
            if improved:
                best_val_reward = val_res["reward_mean"]
                best_val_score = val_res["score_mean"]
                torch.save(
                    {"config": model_cfg, "state_dict": model.state_dict(), "val": val_res},
                    run_dir / "best.pt",
                )

            print(
                f"  upd={update:3d}/{total_updates} steps={env_steps:6d} "
                f"train_r={entry['train_step_reward']:.4f} "
                f"val_r={val_res['reward_mean']:.4f} "
                f"val_score={val_res['score_mean']:.4f}+/-{val_res['score_std']:.4f} "
                f"ent={entry['entropy']:.3f} best_r={best_val_reward:.4f} "
                f"({entry['elapsed_s']:.1f}s)",
                flush=True,
            )

    # Save final weights and evaluate best checkpoint on held-out test50 + seed=42.
    torch.save({"config": model_cfg, "state_dict": model.state_dict()}, run_dir / "last.pt")

    best_ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["state_dict"])
    val_best = evaluate_policy_on_seeds(model, task, VAL_SEEDS, randomize=True, device=device, frame_stack=frame_stack)
    test_best = evaluate_policy_on_seeds(model, task, TEST_SEEDS, randomize=True, device=device, frame_stack=frame_stack)
    seed42_best = evaluate_policy_on_seeds(model, task, [DEFAULT_SEED], randomize=False, device=device, frame_stack=frame_stack)

    report = {
        "config": model_cfg,
        "hyperparams": {
            "total_updates": total_updates,
            "num_envs": num_envs,
            "rollout_steps": rollout_steps,
            "epochs": epochs,
            "minibatch_size": minibatch_size,
            "lr": lr,
            "gamma": gamma,
            "gae_lambda": gae_lambda,
            "clip_coef": clip_coef,
            "ent_coef_start": ent_coef_start,
            "ent_coef_end": ent_coef_end,
        },
        "best_val_reward": best_val_reward,
        "best_val_score": best_val_score,
        "val": val_best,
        "test50": test_best,
        "seed42": seed42_best,
        "history": history,
        "elapsed_s": round(time.time() - start_time, 1),
    }

    report_path = rep_dir / f"{task}_seed_{seed}.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"[DONE] {task} seed={seed} -> "
        f"val={val_best['score_mean']:.4f}+/-{val_best['score_std']:.4f} | "
        f"test50={test_best['score_mean']:.4f}+/-{test_best['score_std']:.4f} | "
        f"seed42={seed42_best['score_mean']:.4f} | saved={report_path}",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO on MediGuard-AI.")
    parser.add_argument("--tasks", default=",".join(TASKS), help="Comma-separated task list")
    parser.add_argument("--seeds", default="0,1,2", help="Comma-separated RL training seeds")
    parser.add_argument("--updates", type=int, default=120)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--rollout-steps", type=int, default=120)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    for task in tasks:
        if task not in TASKS:
            raise ValueError(f"Unknown task: {task}")
        for seed in seeds:
            train_ppo_run(
                task=task,
                seed=seed,
                total_updates=args.updates,
                num_envs=args.num_envs,
                rollout_steps=args.rollout_steps,
                epochs=args.epochs,
                minibatch_size=args.minibatch_size,
                lr=args.lr,
                eval_every=args.eval_every,
                device_str=args.device,
            )


if __name__ == "__main__":
    main()
