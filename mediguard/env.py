"""OpenEnv-compliant MediGuard-AI reinforcement learning environment."""

from __future__ import annotations

from typing import Dict, List, Tuple, Union

import numpy as np
from pydantic import BaseModel, Field

from mediguard.config import (
    DEFAULT_SEED,
    DEFAULT_TRIAGE_PATIENTS,
    EPISODE_LENGTH,
    TASK_PATIENT_MAP,
    TASKS,
)
from mediguard.features import CausalPatientTracker
from mediguard.graders import (
    grade_deterioration_detailed,
    grade_suppression_detailed,
    grade_triage_detailed,
)
from mediguard.reward import Action, PatientCondition, RewardFunction
from mediguard.simulator import PatientSimulator


class ObservationModel(BaseModel):
    """Schema for a single-patient observation dict."""

    heart_rate: float = Field(..., ge=0.0, le=1.0)
    systolic_bp: float = Field(..., ge=0.0, le=1.0)
    diastolic_bp: float = Field(..., ge=0.0, le=1.0)
    spo2: float = Field(..., ge=0.0, le=1.0)
    respiratory_rate: float = Field(..., ge=0.0, le=1.0)
    temperature: float = Field(..., ge=0.0, le=1.0)
    baseline_delta: float = Field(..., ge=0.0, le=1.0)
    hours_observed: float = Field(..., ge=0.0)
    activity: int = Field(..., ge=0, le=4)
    vitals_history: list = Field(...)


class ActionModel(BaseModel):
    action: Union[int, List[int]] = Field(
        ...,
        description="0=Ignore, 1=Verify, 2=Alert. List[int] of length 4 for triage.",
    )


class RewardModel(BaseModel):
    reward: float = Field(..., ge=0.0, le=1.0)
    done: bool = Field(...)
    step: int = Field(..., ge=0)


class MediGuardEnv:
    """
    OpenEnv-compliant RL environment supporting suppression, deterioration, and triage.

    ``reset() -> obs``, ``step(action) -> (obs, reward, done, info)``, ``state() -> dict``.
    When ``randomize=False`` (default), episodes match deterministic ``seed`` benchmarks.
    When ``randomize=True``, patient baselines, event onset times, and triage slot
    orders are randomized per episode to prevent RL timestep/slot memorization.
    """

    def __init__(
        self,
        task: str = "suppression",
        seed: int = DEFAULT_SEED,
        randomize: bool = False,
        episode_length: int = EPISODE_LENGTH,
    ) -> None:
        if task not in TASKS:
            raise ValueError(f"Unknown task '{task}'. Must be one of: {', '.join(TASKS)}.")

        self._task = task
        self._seed = int(seed)
        self._randomize = bool(randomize)
        self._episode_length = int(episode_length)
        self._is_triage = task == "triage"
        self._step = 0
        self._rng = np.random.default_rng(self._seed)

        self._patient_types: List[str] = []
        self._sims: List[PatientSimulator] = []
        self._trackers: List[CausalPatientTracker] = []
        self._reward_fns: List[RewardFunction] = (
            [RewardFunction() for _ in DEFAULT_TRIAGE_PATIENTS]
            if self._is_triage
            else [RewardFunction()]
        )

    @property
    def task(self) -> str:
        return self._task

    @property
    def episode_length(self) -> int:
        return self._episode_length

    @property
    def is_triage(self) -> bool:
        return self._is_triage

    def reset(self, seed: int | None = None) -> Union[Dict, List[Dict]]:
        if seed is not None:
            self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self._step = 0

        for rf in self._reward_fns:
            rf.reset()

        if self._is_triage:
            slots = list(DEFAULT_TRIAGE_PATIENTS)
            if self._randomize:
                perm = self._rng.permutation(len(slots))
                slots = [slots[int(i)] for i in perm]
            self._patient_types = slots
            self._sims = [
                PatientSimulator(
                    patient_type=pt,
                    seed=self._seed + idx * 101,
                    randomize=self._randomize,
                )
                for idx, pt in enumerate(self._patient_types)
            ]
        else:
            pt = TASK_PATIENT_MAP[self._task]
            self._patient_types = [pt]
            self._sims = [
                PatientSimulator(
                    patient_type=pt,
                    seed=self._seed,
                    randomize=self._randomize,
                )
            ]

        self._trackers = [CausalPatientTracker() for _ in self._sims]
        obs_list = [
            tr.update(self._step, sim.get_vitals(), sim.get_activity())
            for tr, sim in zip(self._trackers, self._sims)
        ]
        return obs_list if self._is_triage else obs_list[0]

    def _normalize_actions(self, action: Union[int, List[int], Tuple[int, ...]]) -> List[int]:
        if self._is_triage:
            if isinstance(action, (list, tuple, np.ndarray)):
                actions = [max(0, min(2, int(a))) for a in action]
            else:
                actions = [max(0, min(2, int(action)))] * len(self._sims)
            while len(actions) < len(self._sims):
                actions.append(0)
            return actions[: len(self._sims)]
        if isinstance(action, (list, tuple, np.ndarray)):
            return [max(0, min(2, int(action[0])))]
        return [max(0, min(2, int(action)))]

    def _classify_condition(self, sim: PatientSimulator) -> PatientCondition:
        """
        Clean 3-class ground-truth physiological condition (no DRUG_MASKED in Phase 1).
        Used strictly for reward calculation and grading — never exposed in observations.
        """
        severity = float(sim.get_state().get("deterioration_severity", 0.0))
        if severity > 0.5:
            return PatientCondition.EMERGENCY
        if severity > 0.2:
            return PatientCondition.BORDERLINE

        vitals = sim.get_vitals()
        spo2 = vitals.get("spo2", 97.0)
        temp = vitals.get("temperature", 37.0)
        hr = vitals.get("heart_rate", 75.0)
        if spo2 < 82.0 or temp > 40.5 or hr > 165.0 or hr < 35.0:
            return PatientCondition.EMERGENCY
        if spo2 < 88.0 or temp > 39.0 or hr > 145.0 or hr < 42.0:
            return PatientCondition.BORDERLINE
        return PatientCondition.STABLE

    def get_ground_truth_conditions(self) -> Union[PatientCondition, List[PatientCondition]]:
        """Read-only ground truth for oracle tests, diagnostics, and plots only."""
        conds = [self._classify_condition(sim) for sim in self._sims]
        return conds if self._is_triage else conds[0]

    def get_feature_summary(self) -> Union[Dict, List[Dict]]:
        """Causal label-free feature summary shared by RL wrapper and LLM prompts."""
        summaries = [tr.get_feature_summary() for tr in self._trackers]
        return summaries if self._is_triage else summaries[0]

    def step(
        self, action: Union[int, List[int], Tuple[int, ...]]
    ) -> Tuple[Union[Dict, List[Dict]], float, bool, Dict]:
        actions = self._normalize_actions(action)

        self._step += 1
        for sim in self._sims:
            sim.tick()

        obs_list = [
            tr.update(self._step, sim.get_vitals(), sim.get_activity())
            for tr, sim in zip(self._trackers, self._sims)
        ]

        raw_rewards: List[float] = []
        for act, sim, rf in zip(actions, self._sims, self._reward_fns):
            condition = self._classify_condition(sim)
            raw_rewards.append(rf.compute(Action(act), condition, activity=sim.get_activity()))

        raw_reward = sum(raw_rewards) / len(raw_rewards)
        reward = float(max(0.0, min(1.0, (raw_reward + 1.6) / 3.2)))
        done = self._step >= self._episode_length

        info = {
            "step": self._step,
            "episode_length": self._episode_length,
            "patient_type": list(self._patient_types) if self._is_triage else self._patient_types[0],
            "task": self._task,
            "raw_reward": float(raw_reward),
        }
        return (obs_list if self._is_triage else obs_list[0]), reward, done, info

    def state(self) -> Dict:
        if self._is_triage:
            patient_type: Union[str, List[str]] = list(self._patient_types)
            det_severity: Union[float, List[float]] = [
                float(sim.get_state().get("deterioration_severity", 0.0)) for sim in self._sims
            ]
            current_activity: Union[int, List[int]] = [sim.get_activity() for sim in self._sims]
        else:
            patient_type = self._patient_types[0]
            det_severity = float(self._sims[0].get_state().get("deterioration_severity", 0.0))
            current_activity = self._sims[0].get_activity()

        return {
            "step": self._step,
            "episode_length": self._episode_length,
            "task": self._task,
            "patient_type": patient_type,
            "done": self._step >= self._episode_length,
            "current_activity": current_activity,
            "deterioration_severity": det_severity,
        }

    def get_task_metrics(self) -> Dict:
        """Detailed grader breakdown dict for the current task."""
        if self._task == "suppression":
            return grade_suppression_detailed(self._reward_fns[0].get_stats())
        if self._task == "deterioration":
            return grade_deterioration_detailed(self._reward_fns[0].get_stats())
        return grade_triage_detailed([rf.get_stats() for rf in self._reward_fns])

    def false_alarm_rate_grader(self) -> float:
        return float(grade_suppression_detailed(self._reward_fns[0].get_stats())["score"])

    def deterioration_grader(self) -> float:
        return float(grade_deterioration_detailed(self._reward_fns[0].get_stats())["score"])

    def triage_grader(self) -> float:
        return float(grade_triage_detailed([rf.get_stats() for rf in self._reward_fns])["score"])
