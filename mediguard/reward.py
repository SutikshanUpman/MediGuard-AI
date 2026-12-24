"""Stateful reward function preserving strict optimality for all 3 actions."""

from __future__ import annotations

from enum import Enum
from typing import Dict, List


class Action(Enum):
    IGNORE = 0
    VERIFY = 1
    ALERT = 2


class PatientCondition(Enum):
    STABLE = "stable"
    BORDERLINE = "borderline"
    EMERGENCY = "emergency"


# Every action has a unique physiological regime where it is strictly optimal:
#   STABLE     -> IGNORE (+0.2) beats VERIFY (-0.1) and ALERT (-0.5)
#   BORDERLINE -> VERIFY (+0.7) beats ALERT (+0.2) and IGNORE (-0.2)
#   EMERGENCY  -> ALERT  (+1.0) beats VERIFY (+0.3) and IGNORE (-1.0)
REWARD_TABLE: Dict[Action, Dict[PatientCondition, float]] = {
    Action.ALERT: {
        PatientCondition.EMERGENCY: 1.0,
        PatientCondition.BORDERLINE: 0.2,
        PatientCondition.STABLE: -0.5,
    },
    Action.VERIFY: {
        PatientCondition.EMERGENCY: 0.3,
        PatientCondition.BORDERLINE: 0.7,
        PatientCondition.STABLE: -0.1,
    },
    Action.IGNORE: {
        PatientCondition.EMERGENCY: -1.0,
        PatientCondition.BORDERLINE: -0.2,
        PatientCondition.STABLE: 0.2,
    },
}

ACTIVITY_CONTEXT: Dict[int, float] = {
    0: 1.00,  # resting
    1: 0.40,  # eating
    2: 0.50,  # walking
    3: 1.25,  # distressed
    4: 1.60,  # falling
}

FATIGUE_WINDOW: int = 30
FATIGUE_THRESHOLD: int = 5
FATIGUE_MULTIPLIER: float = 0.6

PERSONALIZATION_STEP: int = 20
PERSONALIZATION_BONUS: float = 0.2


class RewardFunction:
    """
    Computes step reward with activity context multipliers, false-alarm-only
    alarm fatigue, and personalization bonus.
    """

    def __init__(self) -> None:
        self.action_history: List[Action] = []
        self.condition_history: List[PatientCondition] = []
        self.activity_history: List[int] = []
        self.step_count: int = 0

    def reset(self) -> None:
        self.action_history.clear()
        self.condition_history.clear()
        self.activity_history.clear()
        self.step_count = 0

    def compute(
        self,
        action: Action,
        condition: PatientCondition,
        activity: int = 0,
    ) -> float:
        self.step_count += 1
        self.action_history.append(action)
        self.condition_history.append(condition)
        self.activity_history.append(int(activity))

        base_reward = REWARD_TABLE[action][condition]
        ctx = ACTIVITY_CONTEXT.get(int(activity), 1.0)

        if base_reward < 0.0:
            base_reward *= ctx
        elif condition == PatientCondition.EMERGENCY:
            base_reward *= ctx

        # Alarm fatigue tracks FALSE alerts only (ALERT on STABLE), so sustained
        # true alerts during a real deterioration are never penalized.
        fatigue_modifier = 1.0
        recent_actions = self.action_history[-FATIGUE_WINDOW:]
        recent_conditions = self.condition_history[-FATIGUE_WINDOW:]
        recent_false_alerts = sum(
            1
            for a, c in zip(recent_actions, recent_conditions)
            if a == Action.ALERT and c == PatientCondition.STABLE
        )
        if recent_false_alerts > FATIGUE_THRESHOLD:
            fatigue_modifier = FATIGUE_MULTIPLIER

        personalization = 0.0
        if (
            self.step_count > PERSONALIZATION_STEP
            and action == Action.IGNORE
            and condition == PatientCondition.STABLE
        ):
            personalization = PERSONALIZATION_BONUS

        # Apply fatigue scaling only to positive rewards so negative penalties
        # are never softened by crying wolf.
        scaled_base = base_reward * fatigue_modifier if base_reward > 0.0 else base_reward
        return float(scaled_base + personalization * fatigue_modifier)

    def get_stats(self) -> Dict:
        total_alerts = sum(1 for a in self.action_history if a == Action.ALERT)
        total_verifies = sum(1 for a in self.action_history if a == Action.VERIFY)
        total_ignores = sum(1 for a in self.action_history if a == Action.IGNORE)
        return {
            "total_steps": self.step_count,
            "total_alerts": total_alerts,
            "total_verifies": total_verifies,
            "total_ignores": total_ignores,
            "action_history": list(self.action_history),
            "condition_history": list(self.condition_history),
            "activity_history": list(self.activity_history),
        }
