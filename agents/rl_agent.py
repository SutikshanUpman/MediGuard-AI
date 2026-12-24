"""Inference wrapper for trained PyTorch PPO checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np
import torch

from mediguard.gym_wrapper import MediGuardGymEnv
from train.networks import DeepSetsTriageActorCritic, FrameStackedMLPActorCritic


def build_model_from_config(config: Dict) -> torch.nn.Module:
    task = config["task"]
    obs_dim = int(config["obs_dim"])
    hidden_dim = int(config["hidden_dim"])
    num_actions = int(config.get("num_actions", 3))
    if task == "triage":
        return DeepSetsTriageActorCritic(
            patient_obs_dim=obs_dim,
            num_actions=num_actions,
            hidden_dim=hidden_dim,
        )
    return FrameStackedMLPActorCritic(
        obs_dim=obs_dim,
        num_actions=num_actions,
        hidden_dim=hidden_dim,
    )


class RLPolicyAgent:
    """Loads a saved PPO checkpoint and runs deterministic evaluation."""

    def __init__(self, checkpoint_path: Union[str, Path], device: str = "cpu") -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device)
        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
        self.config: Dict = ckpt["config"]
        self.task: str = self.config["task"]
        self.model = build_model_from_config(self.config).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = True) -> Tuple[Union[int, List[int]], np.ndarray]:
        t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits, _ = self.model(t)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        if self.task == "triage":
            act = logits.argmax(dim=-1).squeeze(0).cpu().tolist() if deterministic else (
                torch.distributions.Categorical(logits=logits).sample().squeeze(0).cpu().tolist()
            )
            return [int(a) for a in act], probs
        action_t = (
            logits.argmax(dim=-1).squeeze(0)
            if deterministic
            else torch.distributions.Categorical(logits=logits).sample().squeeze(0)
        )
        return int(action_t.item()), probs


def evaluate_policy_on_seeds(
    model: torch.nn.Module,
    task: str,
    seeds: List[int],
    randomize: bool = True,
    device: torch.device = torch.device("cpu"),
    frame_stack: int = 8,
) -> Dict:
    """Run deterministic policy rollouts across ``seeds`` and return aggregate metrics."""
    was_training = model.training
    model.eval()

    scores: List[float] = []
    mean_rewards: List[float] = []
    metrics_list: List[Dict] = []

    with torch.no_grad():
        for seed in seeds:
            env = MediGuardGymEnv(
                task=task,
                seed=seed,
                randomize=randomize,
                frame_stack=frame_stack,
            )
            obs, _ = env.reset(seed=seed)
            done = False
            tot_r = 0.0
            steps = 0
            while not done:
                t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                logits, _ = model(t)
                if task == "triage":
                    action = logits.argmax(dim=-1).squeeze(0).cpu().numpy()
                else:
                    action = int(logits.argmax(dim=-1).item())
                obs, r, terminated, truncated, _ = env.step(action)
                tot_r += r
                steps += 1
                done = terminated or truncated

            m = env.get_task_metrics()
            metrics_list.append(m)
            scores.append(float(m["score"]))
            mean_rewards.append(tot_r / max(1, steps))

    if was_training:
        model.train()

    summary: Dict = {
        "n_seeds": len(seeds),
        "score_mean": float(np.mean(scores)),
        "score_std": float(np.std(scores)),
        "reward_mean": float(np.mean(mean_rewards)),
        "reward_std": float(np.std(mean_rewards)),
        "per_seed_scores": scores,
        "per_seed_rewards": mean_rewards,
    }
    if task == "suppression":
        for k in ("sensitivity", "specificity", "f1"):
            summary[f"{k}_mean"] = float(np.mean([m[k] for m in metrics_list]))
            summary[f"{k}_std"] = float(np.std([m[k] for m in metrics_list]))
    elif task == "deterioration":
        for k in ("borderline_detect", "emergency_escalate", "false_alarm_rate"):
            summary[f"{k}_mean"] = float(np.mean([m[k] for m in metrics_list]))
            summary[f"{k}_std"] = float(np.std([m[k] for m in metrics_list]))
    else:
        for k in ("ndcg", "f1", "responsiveness", "concentration_penalty", "hesitation_penalty"):
            summary[f"{k}_mean"] = float(np.mean([m[k] for m in metrics_list]))
            summary[f"{k}_std"] = float(np.std([m[k] for m in metrics_list]))
    return summary
