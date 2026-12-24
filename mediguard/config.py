"""Shared constants, normalization ranges, task specs, and provider presets."""

from __future__ import annotations

from typing import Dict, List, Tuple

EPISODE_LENGTH: int = 60
HISTORY_LEN: int = 10
BASELINE_WINDOW: int = 15
SLOPE_WINDOW: int = 8
NUM_ACTIONS: int = 3
NUM_TRIAGE_PATIENTS: int = 4

VITAL_KEYS: List[str] = [
    "heart_rate",
    "systolic_bp",
    "diastolic_bp",
    "spo2",
    "respiratory_rate",
    "temperature",
]

TREND_KEYS: List[str] = [
    "heart_rate",
    "systolic_bp",
    "spo2",
    "respiratory_rate",
    "temperature",
]

NORM_RANGES: Dict[str, Tuple[float, float]] = {
    "heart_rate": (30.0, 200.0),
    "systolic_bp": (60.0, 220.0),
    "diastolic_bp": (30.0, 140.0),
    "spo2": (70.0, 100.0),
    "respiratory_rate": (5.0, 40.0),
    "temperature": (34.0, 42.0),
}

ACTIVITY_NAMES: Dict[int, str] = {
    0: "resting",
    1: "eating",
    2: "walking",
    3: "distressed",
    4: "falling",
}

ACTION_LABELS: Dict[int, str] = {
    0: "IGNORE",
    1: "VERIFY",
    2: "ALERT",
}

TASKS: Tuple[str, ...] = ("suppression", "deterioration", "triage")

TASK_PATIENT_MAP: Dict[str, str] = {
    "suppression": "hypertensive",
    "deterioration": "deteriorating",
}

DEFAULT_TRIAGE_PATIENTS: List[str] = [
    "healthy",
    "hypertensive",
    "post_op",
    "deteriorating",
]

# Reproducible seed splits
DEFAULT_SEED: int = 42
TRAIN_SEED_RANGE: Tuple[int, int] = (0, 10000)
VAL_SEEDS: List[int] = list(range(20000, 20020))
TEST_SEEDS: List[int] = list(range(30000, 30050))
LLM_EVAL_SEEDS: List[int] = [30000, 30001, 30002]

# Task 2 (Deterioration) grading constants
DET_MIN_EPISODE_LEN: int = 5
DET_BORDERLINE_WEIGHT: float = 0.40
DET_EMERGENCY_WEIGHT: float = 0.60
DET_DELAY_WINDOW: int = 15
DET_SEARCH_GRACE: int = 10
DET_FALSE_ALARM_THRESHOLD: float = 0.08
DET_FALSE_ALARM_SLOPE: float = 1.2
DET_FALSE_ALARM_CAP: float = 0.40

# Task 3 (Triage) grading constants
TRIAGE_NDCG_WEIGHT: float = 0.50
TRIAGE_F1_WEIGHT: float = 0.30
TRIAGE_RESP_WEIGHT: float = 0.20
TRIAGE_CONC_THRESHOLD: float = 0.50
TRIAGE_CONC_SLOPE: float = 0.50
TRIAGE_CONC_CAP: float = 0.20
TRIAGE_HESIT_THRESHOLD: float = 0.20
TRIAGE_HESIT_SLOPE: float = 0.15
TRIAGE_HESIT_CAP: float = 0.12
TRIAGE_MAX_LAG: int = 10

# OpenAI-compatible LLM provider presets (Groq is default)
PROVIDER_PRESETS: Dict[str, Dict[str, object]] = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_envs": ("GROQ_API_KEY", "API_KEY", "OPENAI_API_KEY"),
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "key_envs": ("OPENROUTER_API_KEY", "API_KEY", "OPENAI_API_KEY"),
    },
    "hf": {
        "base_url": "https://router.huggingface.co/v1",
        "key_envs": ("HF_TOKEN", "API_KEY", "OPENAI_API_KEY"),
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "key_envs": ("OPENAI_API_KEY", "API_KEY"),
    },
}

DEFAULT_PROVIDER: str = "groq"


def denormalize_vital(key: str, value: float) -> float:
    """Convert a normalized [0, 1] vital back to physical units."""
    lo, hi = NORM_RANGES[key]
    return lo + value * (hi - lo)
