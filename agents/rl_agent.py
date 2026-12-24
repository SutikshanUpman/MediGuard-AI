"""Inference wrapper and local/HF Hub loader for trained PyTorch PPO checkpoints."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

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


BEST_SEEDS: Dict[str, str] = {
    # Matches highest clean validation metric per task in eval._load_best_rl_agent:
    # suppression -> seed_2 (best_val_score=0.8477),
    # deterioration -> seed_0 (promoted last.pt, test50_reward=0.6853),
    # triage -> seed_0 (best_val_score=0.9056).
    "suppression": "seed_2",
    "deterioration": "seed_0",
    "triage": "seed_0",
}


def resolve_checkpoint(
    task: str,
    models_dir: Path = Path("models"),
    hf_repo: Optional[str] = None,
) -> Optional[Path]:
    """
    Resolve the best PPO checkpoint path for ``task``:
      1. Local ``models/{task}/{BEST_SEEDS[task]}/best.pt``, then ``seed_0``,
         then first sorted ``seed_*/best.pt``.
      2. Optional ``MEDIGUARD_HF_MODEL_REPO`` on Hugging Face Hub, trying
         ``{task}/{best_seed}/best.pt`` (and ``models/...`` prefix) first,
         then standardized ``seed_0/best.pt`` / ``{task}/best.pt`` fallbacks.
    Returns ``None`` if neither local weights nor an HF Hub repo are available.
    """
    best_seed = BEST_SEEDS.get(task, "seed_0")
    local_candidates = [
        models_dir / task / best_seed / "best.pt",
        models_dir / task / "seed_0" / "best.pt",
    ]
    for cand in local_candidates:
        if cand.exists():
            return cand

    candidates = sorted(models_dir.glob(f"{task}/seed_*/best.pt"))
    if candidates:
        return candidates[0]

    repo_id = (hf_repo if hf_repo is not None else os.getenv("MEDIGUARD_HF_MODEL_REPO", "")).strip()
    if not repo_id:
        return None

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return None

    hub_filenames = [
        f"{task}/{best_seed}/best.pt",
        f"models/{task}/{best_seed}/best.pt",
    ]
    if best_seed != "seed_0":
        hub_filenames.extend([f"{task}/seed_0/best.pt", f"models/{task}/seed_0/best.pt"])
    hub_filenames.append(f"{task}/best.pt")

    for filename in hub_filenames:
        try:
            downloaded = hf_hub_download(repo_id=repo_id, filename=filename)
            return Path(downloaded)
        except Exception:
            continue
    return None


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
            if deterministic:
                act_t = logits.argmax(dim=-1)
            else:
                act_t = torch.distributions.Categorical(logits=logits).sample()
            return [int(a) for a in act_t.squeeze(0).cpu().tolist()], probs

        if deterministic:
            action_t = logits.argmax(dim=-1).squeeze(0)
        else:
            action_t = torch.distributions.Categorical(logits=logits).sample().squeeze(0)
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
