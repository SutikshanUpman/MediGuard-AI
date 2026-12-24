"""ICU patient vital-sign simulator with optional domain randomization."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from mediguard.config import NORM_RANGES

VALID_PATIENT_TYPES = ("healthy", "hypertensive", "deteriorating", "post_op", "unstable")


class PatientSimulator:
    """
    Simulates a single ICU patient's vital signs over discrete timesteps.

    When ``randomize=False`` (default), parameters match the deterministic
    OpenEnv benchmark configuration for reproducible evaluation.
    When ``randomize=True``, baselines, onset times, and crisis windows are
    sampled from the simulator's RNG so RL agents cannot memorize a timestep.
    """

    def __init__(
        self,
        patient_type: str = "healthy",
        seed: Optional[int] = None,
        baseline_hr: Optional[float] = None,
        baseline_sys_bp: Optional[float] = None,
        baseline_dia_bp: Optional[float] = None,
        randomize: bool = False,
    ):
        self.rng = np.random.default_rng(seed)
        self.patient_type = patient_type if patient_type in VALID_PATIENT_TYPES else "healthy"
        self.randomize = randomize

        self._custom_baseline_hr = baseline_hr
        self._custom_baseline_sys_bp = baseline_sys_bp
        self._custom_baseline_dia_bp = baseline_dia_bp

        self.activity_weights = np.array([0.70, 0.10, 0.10, 0.05, 0.05], dtype=np.float64)

        self.timestep = 0
        self.current_activity = 0
        self.deterioration_start_time: Optional[int] = None
        self.deterioration_ramp_steps: int = 30
        self.deterioration_severity: float = 0.0
        self.crisis_window: Optional[Tuple[int, int]] = None
        self._artifact_steps_left: int = 0
        self._artifact_kind: Optional[str] = None
        self._artifact_offset: float = 0.0

        self._initialize_baselines(baseline_hr, baseline_sys_bp, baseline_dia_bp)
        self._initialize_events()
        self.current_vitals = self._generate_baseline_vitals()
        self.last_vitals = self.current_vitals.copy()

    def _jitter(self, value: float, spread: float) -> float:
        if not self.randomize:
            return value
        return float(value + self.rng.uniform(-spread, spread))

    def _initialize_baselines(
        self,
        baseline_hr: Optional[float] = None,
        baseline_sys_bp: Optional[float] = None,
        baseline_dia_bp: Optional[float] = None,
    ) -> None:
        defaults = {
            "healthy": (75.0, 120.0, 80.0, 98.0, 16.0, 37.0),
            "hypertensive": (78.0, 150.0, 95.0, 97.0, 16.0, 37.0),
            "deteriorating": (72.0, 118.0, 78.0, 98.0, 15.0, 37.1),
            "post_op": (88.0, 100.0, 65.0, 96.0, 18.0, 36.8),
            "unstable": (80.0, 125.0, 82.0, 97.0, 17.0, 37.2),
        }
        hr, sbp, dbp, spo2, rr, temp = defaults[self.patient_type]

        if self.patient_type == "hypertensive":
            # Wider randomized baseline variation so RL cannot rely on fixed thresholds.
            self.baseline_hr = baseline_hr if baseline_hr is not None else self._jitter(hr, 14.0)
            self.baseline_sys_bp = (
                baseline_sys_bp if baseline_sys_bp is not None else self._jitter(sbp, 18.0)
            )
            self.baseline_dia_bp = (
                baseline_dia_bp if baseline_dia_bp is not None else self._jitter(dbp, 10.0)
            )
            self.baseline_spo2 = float(np.clip(self._jitter(spo2, 1.5), 93.5, 99.5))
            self.baseline_rr = self._jitter(rr, 3.0)
            self.baseline_temp = self._jitter(temp, 0.4)
            return

        self.baseline_hr = baseline_hr if baseline_hr is not None else self._jitter(hr, 8.0)
        self.baseline_sys_bp = (
            baseline_sys_bp if baseline_sys_bp is not None else self._jitter(sbp, 10.0)
        )
        self.baseline_dia_bp = (
            baseline_dia_bp if baseline_dia_bp is not None else self._jitter(dbp, 6.0)
        )
        self.baseline_spo2 = float(np.clip(self._jitter(spo2, 1.0), 94.0, 99.5))
        self.baseline_rr = self._jitter(rr, 2.0)
        self.baseline_temp = self._jitter(temp, 0.3)

    def _initialize_events(self) -> None:
        self.deterioration_start_time = None
        self.deterioration_ramp_steps = 30
        self.deterioration_severity = 0.0
        self.crisis_window = None
        self._artifact_steps_left = 0
        self._artifact_kind = None
        self._artifact_offset = 0.0

        if self.patient_type == "deteriorating":
            if self.randomize:
                self.deterioration_start_time = int(self.rng.integers(10, 31))
                self.deterioration_ramp_steps = int(self.rng.integers(24, 34))
            else:
                self.deterioration_start_time = 30
                self.deterioration_ramp_steps = 30

        elif self.patient_type == "hypertensive":
            # Single clean crisis window (replaces duplicate step-30 + step-38..45 spikes).
            if self.randomize:
                start = int(self.rng.integers(16, 46))
                duration = int(self.rng.integers(6, 11))
                self.crisis_window = (start, start + duration - 1)
            else:
                self.crisis_window = (38, 45)

    def _generate_baseline_vitals(self) -> Dict[str, float]:
        return {
            "heart_rate": float(self.baseline_hr + self.rng.normal(0.0, 3.0)),
            "systolic_bp": float(self.baseline_sys_bp + self.rng.normal(0.0, 5.0)),
            "diastolic_bp": float(self.baseline_dia_bp + self.rng.normal(0.0, 3.0)),
            "spo2": float(np.clip(self.baseline_spo2 + self.rng.normal(0.0, 0.8), 70.0, 100.0)),
            "respiratory_rate": float(self.baseline_rr + self.rng.normal(0.0, 1.5)),
            "temperature": float(self.baseline_temp + self.rng.normal(0.0, 0.2)),
        }

    def _apply_activity_effects(self, vitals: Dict[str, float], activity: int) -> Dict[str, float]:
        modified = vitals.copy()
        if self.patient_type == "hypertensive":
            # Stronger benign exertion excursions so context-blind rules trigger false alarms.
            if activity == 1:  # eating
                modified["heart_rate"] += float(self.rng.uniform(14.0, 24.0))
                modified["systolic_bp"] += float(self.rng.uniform(10.0, 18.0))
                modified["respiratory_rate"] += float(self.rng.uniform(2.0, 5.0))
                modified["spo2"] -= float(self.rng.uniform(1.0, 2.2))
            elif activity == 2:  # walking
                modified["heart_rate"] += float(self.rng.uniform(28.0, 50.0))
                modified["systolic_bp"] += float(self.rng.uniform(18.0, 32.0))
                modified["respiratory_rate"] += float(self.rng.uniform(6.0, 11.0))
                modified["spo2"] -= float(self.rng.uniform(2.0, 4.0))
            elif activity == 3:  # distressed
                modified["heart_rate"] += float(self.rng.uniform(18.0, 32.0))
                modified["systolic_bp"] += float(self.rng.uniform(16.0, 28.0))
                modified["diastolic_bp"] += float(self.rng.uniform(10.0, 16.0))
                modified["respiratory_rate"] += float(self.rng.uniform(5.0, 10.0))
            elif activity == 4:  # falling
                modified["heart_rate"] += float(self.rng.uniform(30.0, 48.0))
                modified["systolic_bp"] += float(self.rng.uniform(20.0, 34.0))
                modified["respiratory_rate"] += float(self.rng.uniform(8.0, 12.0))
            return modified

        if activity == 1:  # eating
            modified["heart_rate"] += float(self.rng.uniform(10.0, 15.0))
            modified["systolic_bp"] += float(self.rng.uniform(5.0, 10.0))
            modified["respiratory_rate"] += float(self.rng.uniform(2.0, 3.0))
        elif activity == 2:  # walking
            modified["heart_rate"] += float(self.rng.uniform(20.0, 40.0))
            modified["systolic_bp"] += float(self.rng.uniform(10.0, 20.0))
            modified["respiratory_rate"] += float(self.rng.uniform(5.0, 8.0))
            modified["spo2"] -= float(self.rng.uniform(1.0, 2.0))
        elif activity == 3:  # distressed
            modified["heart_rate"] += float(self.rng.uniform(15.0, 30.0))
            modified["systolic_bp"] += float(self.rng.uniform(15.0, 25.0))
            modified["diastolic_bp"] += float(self.rng.uniform(10.0, 15.0))
            modified["respiratory_rate"] += float(self.rng.uniform(5.0, 10.0))
        elif activity == 4:  # falling
            modified["heart_rate"] += float(self.rng.uniform(30.0, 50.0))
            modified["systolic_bp"] += float(self.rng.uniform(20.0, 35.0))
            modified["respiratory_rate"] += float(self.rng.uniform(8.0, 12.0))
        return modified

    def _apply_events(self, vitals: Dict[str, float]) -> Tuple[Dict[str, float], float]:
        """Apply patient-type-specific deterioration or acute crisis. Returns (vitals, smoothing)."""
        modified = vitals.copy()
        smoothing = 0.3

        if self.patient_type == "unstable":
            self.deterioration_severity = 0.0
            if self.rng.random() < 0.10:
                target = ["heart_rate", "systolic_bp", "spo2", "respiratory_rate"][
                    int(self.rng.integers(0, 4))
                ]
                if target == "spo2":
                    modified["spo2"] -= float(self.rng.uniform(5.0, 15.0))
                else:
                    modified[target] += float(self.rng.uniform(20.0, 40.0))
            return modified, smoothing

        if self.patient_type == "hypertensive":
            if self.crisis_window is not None:
                start, end = self.crisis_window
                if start <= self.timestep <= end:
                    # Softened coherent multi-vital hypertensive crisis (resting, severity=0.60
                    # -> EMERGENCY). No single vital alone screams emergency; all 6 shift together.
                    self._artifact_steps_left = 0
                    self._artifact_kind = None
                    self.current_activity = 0
                    self.deterioration_severity = 0.60
                    modified["heart_rate"] += float(26.0 + self.rng.normal(0.0, 2.5))
                    modified["spo2"] -= float(5.0 + self.rng.normal(0.0, 0.7))
                    modified["systolic_bp"] += float(18.0 + self.rng.normal(0.0, 3.0))
                    modified["diastolic_bp"] += float(10.0 + self.rng.normal(0.0, 2.0))
                    modified["respiratory_rate"] += float(5.5 + self.rng.normal(0.0, 1.0))
                    modified["temperature"] += float(0.6 + self.rng.normal(0.0, 0.1))
                    smoothing = 0.45
                    return modified, smoothing
            self.deterioration_severity = 0.0
            return modified, smoothing

        if self.patient_type == "deteriorating":
            if (
                self.deterioration_start_time is None
                or self.timestep < self.deterioration_start_time
            ):
                self.deterioration_severity = 0.0
                return modified, smoothing

            elapsed = self.timestep - self.deterioration_start_time
            sev = min(elapsed / max(1, self.deterioration_ramp_steps), 1.0)
            self.deterioration_severity = float(sev)
            noise_scale = 1.0 + sev * 1.5

            modified["temperature"] += float(sev * 3.0 + self.rng.normal(0.0, 0.1 * noise_scale))
            modified["heart_rate"] += float(sev * 50.0 + self.rng.normal(0.0, 2.0 * noise_scale))
            modified["systolic_bp"] -= float(sev * 30.0 + self.rng.normal(0.0, 3.0 * noise_scale))
            modified["diastolic_bp"] -= float(sev * 20.0 + self.rng.normal(0.0, 2.0 * noise_scale))
            modified["spo2"] -= float(sev * 6.5 + self.rng.normal(0.0, 0.5 * noise_scale))
            modified["respiratory_rate"] += float(sev * 10.0 + self.rng.normal(0.0, 1.0 * noise_scale))
            return modified, smoothing

        self.deterioration_severity = 0.0
        return modified, smoothing

    def _smooth_transition(self, target: Dict[str, float], smoothing: float) -> Dict[str, float]:
        return {
            key: float((1.0 - smoothing) * self.last_vitals[key] + smoothing * target[key])
            for key in target
        }

    def _clip_vitals(self, vitals: Dict[str, float]) -> Dict[str, float]:
        return {
            key: float(np.clip(vitals[key], NORM_RANGES[key][0], NORM_RANGES[key][1]))
            for key in vitals
        }

    def get_activity(self) -> int:
        return int(self.current_activity)

    def get_vitals(self) -> Dict[str, float]:
        return self.current_vitals.copy()

    def _maybe_apply_sensor_artifact(self, vitals: Dict[str, float]) -> Dict[str, float]:
        """
        Inject occasional 1-2 step single-vital self-correcting excursions:
          - hypertensive (outside active crisis): probe/sensor artifact (~0.21 chance)
          - post_op (always STABLE): benign pain/movement excursion (~0.16 chance)

        Strictly 1 vital per excursion, applied only to the displayed reading
        (never to ``last_vitals``) and bounded inside STABLE physiological limits
        so ground-truth condition never flips.
        """
        if self.patient_type == "hypertensive":
            if self.deterioration_severity > 0.0:
                return vitals
            prob = 0.21
            kinds = ["spo2", "heart_rate", "systolic_bp"]
        elif self.patient_type == "post_op":
            prob = 0.16
            kinds = ["heart_rate", "respiratory_rate", "spo2"]
        else:
            return vitals

        if self._artifact_steps_left <= 0:
            if self.rng.random() >= prob:
                return vitals
            self._artifact_steps_left = int(self.rng.integers(1, 3))
            self._artifact_kind = str(self.rng.choice(kinds))
            if self._artifact_kind == "spo2":
                self._artifact_offset = -float(self.rng.uniform(6.5, 9.5))
            elif self._artifact_kind == "heart_rate":
                self._artifact_offset = float(self.rng.uniform(28.0, 42.0))
            elif self._artifact_kind == "respiratory_rate":
                self._artifact_offset = float(self.rng.uniform(6.0, 10.0))
            else:
                self._artifact_offset = float(self.rng.uniform(30.0, 48.0))

        observed = vitals.copy()
        kind = self._artifact_kind
        if kind == "spo2":
            observed["spo2"] = float(max(88.5, observed["spo2"] + self._artifact_offset))
        elif kind == "heart_rate":
            observed["heart_rate"] = float(min(143.0, observed["heart_rate"] + self._artifact_offset))
        elif kind == "respiratory_rate":
            observed["respiratory_rate"] = float(min(36.0, observed["respiratory_rate"] + self._artifact_offset))
        elif kind == "systolic_bp":
            observed["systolic_bp"] = float(min(220.0, observed["systolic_bp"] + self._artifact_offset))

        self._artifact_steps_left -= 1
        return observed

    def tick(self) -> None:
        self.timestep += 1
        self.current_activity = int(self.rng.choice([0, 1, 2, 3, 4], p=self.activity_weights))

        vitals = self._generate_baseline_vitals()
        vitals = self._apply_activity_effects(vitals, self.current_activity)
        vitals, smoothing = self._apply_events(vitals)
        vitals = self._smooth_transition(vitals, smoothing=smoothing)
        vitals = self._clip_vitals(vitals)

        # Keep true smoothed physiology inside STABLE bounds outside crisis.
        if (
            self.patient_type in ("hypertensive", "post_op")
            and self.deterioration_severity == 0.0
        ):
            vitals["heart_rate"] = float(min(143.0, vitals["heart_rate"]))
            vitals["spo2"] = float(max(88.5, vitals["spo2"]))

        self.last_vitals = vitals.copy()
        self.current_vitals = self._clip_vitals(self._maybe_apply_sensor_artifact(vitals))

    def reset(
        self,
        patient_type: Optional[str] = None,
        seed: Optional[int] = None,
        randomize: Optional[bool] = None,
    ) -> None:
        if patient_type is not None:
            self.patient_type = patient_type if patient_type in VALID_PATIENT_TYPES else "healthy"
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if randomize is not None:
            self.randomize = randomize

        self.timestep = 0
        self.current_activity = 0
        self._initialize_baselines(
            self._custom_baseline_hr,
            self._custom_baseline_sys_bp,
            self._custom_baseline_dia_bp,
        )
        self._initialize_events()
        self.current_vitals = self._clip_vitals(self._generate_baseline_vitals())
        self.last_vitals = self.current_vitals.copy()

    def get_state(self) -> Dict:
        return {
            "timestep": self.timestep,
            "patient_type": self.patient_type,
            "baselines": {
                "hr": self.baseline_hr,
                "sys_bp": self.baseline_sys_bp,
                "dia_bp": self.baseline_dia_bp,
                "spo2": self.baseline_spo2,
                "rr": self.baseline_rr,
                "temp": self.baseline_temp,
            },
            "current_vitals": self.get_vitals(),
            "current_activity": int(self.current_activity),
            "deterioration_severity": float(self.deterioration_severity),
            "deterioration_start_time": self.deterioration_start_time,
            "crisis_window": self.crisis_window,
        }
