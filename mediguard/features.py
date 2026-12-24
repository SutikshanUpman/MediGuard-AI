"""Strictly causal, label-free vital-sign tracking and feature extraction."""

from __future__ import annotations

from collections import deque
from typing import Dict, List

import numpy as np

from mediguard.config import (
    BASELINE_WINDOW,
    HISTORY_LEN,
    NORM_RANGES,
    SLOPE_WINDOW,
    TREND_KEYS,
    VITAL_KEYS,
)

_TREND_INDICES = [VITAL_KEYS.index(k) for k in TREND_KEYS]


def normalize_vitals(raw: Dict[str, float]) -> np.ndarray:
    """Normalize raw vitals dictionary into [0, 1] array ordered by VITAL_KEYS."""
    arr = np.empty(len(VITAL_KEYS), dtype=np.float64)
    for i, key in enumerate(VITAL_KEYS):
        lo, hi = NORM_RANGES[key]
        arr[i] = np.clip((raw[key] - lo) / (hi - lo), 0.0, 1.0)
    return arr


def _linear_slope(values: np.ndarray) -> float:
    """Causal OLS slope per timestep over a 1D window."""
    n = len(values)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=np.float64)
    x_centered = x - x.mean()
    denom = float(np.dot(x_centered, x_centered))
    if denom == 0.0:
        return 0.0
    y_centered = values - values.mean()
    return float(np.dot(x_centered, y_centered) / denom)


class CausalPatientTracker:
    """
    Maintains a purely causal (past-and-present-only, label-free) rolling
    baseline using the median over the last ``baseline_window`` timesteps.

    Both the Gymnasium RL wrapper and the LLM prompt builder consume
    ``get_feature_summary()`` so both agents observe identical features.
    """

    def __init__(
        self,
        baseline_window: int = BASELINE_WINDOW,
        history_len: int = HISTORY_LEN,
        slope_window: int = SLOPE_WINDOW,
    ) -> None:
        self.baseline_window = baseline_window
        self.history_len = history_len
        self.slope_window = slope_window
        max_len = max(baseline_window, history_len, slope_window)
        self._buffer: deque[np.ndarray] = deque(maxlen=max_len)
        self._last_summary: Dict = {}

    def reset(self) -> None:
        self._buffer.clear()
        self._last_summary = {}

    def update(self, step: int, raw_vitals: Dict[str, float], activity: int) -> Dict:
        """Append the current reading and return the OpenEnv observation dict."""
        norm = normalize_vitals(raw_vitals)
        self._buffer.append(norm)

        arr = np.asarray(self._buffer, dtype=np.float64)

        # Causal rolling median over past-and-present readings only (never reads
        # future steps or condition labels, and resists 1-2 step sensor glitches).
        baseline_slice = arr[-self.baseline_window :]
        rolling_median = np.median(baseline_slice, axis=0)
        signed_deltas = norm - rolling_median
        baseline_delta = float(np.clip(np.mean(np.abs(signed_deltas)), 0.0, 1.0))

        # Causal linear trend slopes over recent vitals.
        slope_slice = arr[-self.slope_window :]
        trend_slopes = {
            key: _linear_slope(slope_slice[:, idx])
            for key, idx in zip(TREND_KEYS, _TREND_INDICES)
        }

        # Padded history [HISTORY_LEN][6] for OpenEnv spec compatibility.
        hist_slice = arr[-self.history_len :]
        pad_count = self.history_len - len(hist_slice)
        padded_history: List[List[float]] = [[0.0] * len(VITAL_KEYS) for _ in range(pad_count)]
        padded_history.extend(hist_slice.tolist())

        obs = {
            "heart_rate": float(norm[0]),
            "systolic_bp": float(norm[1]),
            "diastolic_bp": float(norm[2]),
            "spo2": float(norm[3]),
            "respiratory_rate": float(norm[4]),
            "temperature": float(norm[5]),
            "baseline_delta": baseline_delta,
            "hours_observed": float(step / 10.0),
            "activity": int(activity),
            "vitals_history": padded_history,
        }

        self._last_summary = {
            "step": int(step),
            "vitals": norm.astype(np.float32),
            "rolling_median": rolling_median.astype(np.float32),
            "signed_deltas": signed_deltas.astype(np.float32),
            "baseline_delta": baseline_delta,
            "trend_slopes": trend_slopes,
            "activity": int(activity),
            "history": np.asarray(padded_history, dtype=np.float32),
        }
        return obs

    def get_feature_summary(self) -> Dict:
        return self._last_summary
