"""Gymnasium wrapper for MediGuard-AI with strictly causal frame-stacked features."""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from mediguard.config import (
    DEFAULT_SEED,
    EPISODE_LENGTH,
    NUM_ACTIONS,
    NUM_TRIAGE_PATIENTS,
    TREND_KEYS,
)
from mediguard.env import MediGuardEnv

FRAME_STACK: int = 8
NUM_ACTIVITIES: int = 5
# Per-step causal vector: vitals(6) + signed_deltas(6) + baseline_delta(1) + activity_onehot(5) = 18
PER_STEP_DIM: int = 6 + 6 + 1 + NUM_ACTIVITIES
SLOPE_DIM: int = len(TREND_KEYS)  # 5
# Total per-patient obs vector: frame_stack * 18 + slopes(5) = 149 (NO step_frac, NO patient id!)
PATIENT_OBS_DIM: int = FRAME_STACK * PER_STEP_DIM + SLOPE_DIM


def _encode_step_frame(summary: Dict) -> np.ndarray:
    """Encode a single causal feature summary into an 18-dim float32 vector."""
    vitals = np.asarray(summary["vitals"], dtype=np.float32)  # (6,)
    deltas = np.clip(np.asarray(summary["signed_deltas"], dtype=np.float32) * 3.0, -3.0, 3.0)  # (6,)
    b_delta = np.array([np.clip(float(summary["baseline_delta"]) * 3.0, 0.0, 3.0)], dtype=np.float32)
    act_oh = np.zeros(NUM_ACTIVITIES, dtype=np.float32)
    act_idx = int(summary["activity"])
    if 0 <= act_idx < NUM_ACTIVITIES:
        act_oh[act_idx] = 1.0
    return np.concatenate([vitals, deltas, b_delta, act_oh], axis=0)


def _encode_slopes(summary: Dict) -> np.ndarray:
    slopes = summary["trend_slopes"]
    vals = [float(slopes.get(k, 0.0)) * 10.0 for k in TREND_KEYS]
    return np.clip(np.asarray(vals, dtype=np.float32), -3.0, 3.0)


class MediGuardGymEnv(gym.Env):
    """
    Standard Gymnasium wrapper around ``MediGuardEnv``.

    Design guarantees:
      - Strictly causal, label-free features (rolling median baseline + OLS slopes).
      - ``step_frac`` / elapsed clock and patient slot index are deliberately excluded
        so policies cannot memorize episode timing or slot IDs.
      - Frame-stacked last ``frame_stack=8`` steps for temporal context without RNN BPTT.
      - Single-patient tasks: ``obs=(149,)``, ``action=Discrete(3)``.
      - Triage task: ``obs=(4, 149)``, ``action=MultiDiscrete([3, 3, 3, 3])``.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        task: str = "suppression",
        seed: int = DEFAULT_SEED,
        randomize: bool = True,
        frame_stack: int = FRAME_STACK,
        episode_length: int = EPISODE_LENGTH,
    ) -> None:
        super().__init__()
        self._env = MediGuardEnv(
            task=task,
            seed=seed,
            randomize=randomize,
            episode_length=episode_length,
        )
        self.task = task
        self.randomize = randomize
        self.frame_stack = int(frame_stack)
        self.is_triage = self._env.is_triage
        self._obs_dim = self.frame_stack * PER_STEP_DIM + SLOPE_DIM
        self._num_patients = NUM_TRIAGE_PATIENTS if self.is_triage else 1
        self._rng = np.random.default_rng(seed)

        if self.is_triage:
            self.observation_space = spaces.Box(
                low=-5.0,
                high=5.0,
                shape=(NUM_TRIAGE_PATIENTS, self._obs_dim),
                dtype=np.float32,
            )
            self.action_space = spaces.MultiDiscrete([NUM_ACTIONS] * NUM_TRIAGE_PATIENTS)
        else:
            self.observation_space = spaces.Box(
                low=-5.0,
                high=5.0,
                shape=(self._obs_dim,),
                dtype=np.float32,
            )
            self.action_space = spaces.Discrete(NUM_ACTIONS)

        self._stacks: List[deque[np.ndarray]] = [
            deque(maxlen=self.frame_stack) for _ in range(self._num_patients)
        ]

    def _build_obs(self, reset_stacks: bool = False) -> np.ndarray:
        raw_summary = self._env.get_feature_summary()
        summaries = raw_summary if self.is_triage else [raw_summary]

        rows: List[np.ndarray] = []
        for idx, summary in enumerate(summaries):
            frame = _encode_step_frame(summary)
            stack = self._stacks[idx]
            if reset_stacks or len(stack) == 0:
                stack.clear()
                for _ in range(self.frame_stack):
                    stack.append(frame.copy())
            else:
                stack.append(frame)
            slopes = _encode_slopes(summary)
            flat = np.concatenate([np.concatenate(list(stack), axis=0), slopes], axis=0)
            rows.append(np.clip(flat, -5.0, 5.0).astype(np.float32))

        if self.is_triage:
            return np.stack(rows, axis=0)
        return rows[0]

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        if seed is None and self.randomize:
            ep_seed = int(self._rng.integers(0, 10_000))
        elif seed is None:
            ep_seed = None
        else:
            ep_seed = int(seed)

        self._env.reset(seed=ep_seed)
        obs = self._build_obs(reset_stacks=True)
        return obs, {"task": self.task, "seed": ep_seed}

    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        if self.is_triage:
            act_in = [int(a) for a in np.asarray(action).reshape(-1)]
        else:
            act_in = int(np.asarray(action).item())

        _, reward, done, info = self._env.step(act_in)
        obs = self._build_obs(reset_stacks=False)

        terminated = bool(done)
        truncated = False
        if terminated:
            info["metrics"] = self._env.get_task_metrics()
        return obs, float(reward), terminated, truncated, info

    def get_task_metrics(self) -> Dict:
        return self._env.get_task_metrics()

    def get_ground_truth_conditions(self):
        return self._env.get_ground_truth_conditions()
