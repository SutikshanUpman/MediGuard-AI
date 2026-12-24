"""Rule-based baseline agents using causal vitals, deltas, and trend slopes."""

from __future__ import annotations

from typing import Dict, List, Optional

IGNORE = 0
VERIFY = 1
ALERT = 2


def _urgency_score(obs: Dict, summary: Optional[Dict] = None) -> float:
    """Compute a simple causal urgency heuristic in [0, 1+] for ranking/thresholds."""
    activity = int(obs.get("activity", 0))
    delta = float(obs.get("baseline_delta", 0.0))
    spo2 = float(obs.get("spo2", 0.9))
    hr = float(obs.get("heart_rate", 0.3))
    temp = float(obs.get("temperature", 0.4))
    rr = float(obs.get("respiratory_rate", 0.3))

    slopes = summary.get("trend_slopes", {}) if summary else {}
    spo2_drop = max(0.0, -float(slopes.get("spo2", 0.0)))
    temp_rise = max(0.0, float(slopes.get("temperature", 0.0)))
    hr_rise = max(0.0, float(slopes.get("heart_rate", 0.0)))

    # Discount moderate exertion spikes while eating/walking.
    activity_factor = 0.55 if activity in (1, 2) else (1.2 if activity in (3, 4) else 1.0)

    score = (
        2.4 * delta * activity_factor
        + max(0.0, 0.78 - spo2) * 3.0
        + max(0.0, temp - 0.50) * 2.4
        + max(0.0, hr - 0.58) * 1.4
        + max(0.0, rr - 0.55) * 0.9
        + spo2_drop * 14.0
        + temp_rise * 14.0
        + hr_rise * 8.0
    )
    return float(score)


def baseline_agent(obs: Dict, feature_summary: Optional[Dict] = None) -> int:
    """Single-patient causal rule-based agent (no episode-clock heuristics)."""
    spo2 = float(obs.get("spo2", 0.9))
    hr = float(obs.get("heart_rate", 0.3))
    temp = float(obs.get("temperature", 0.4))

    # Hard absolute safety triggers regardless of activity.
    if spo2 < 0.40 or temp > 0.80 or hr > 0.78:
        return ALERT

    score = _urgency_score(obs, feature_summary)
    if score >= 0.95:
        return ALERT
    if score >= 0.45:
        return VERIFY
    return IGNORE


def triage_baseline(
    obs_list: List[Dict],
    feature_summaries: Optional[List[Dict]] = None,
) -> List[int]:
    """
    Cross-patient triage baseline that scores each patient causally and
    escalates the most urgent patient relative to the ward.
    """
    summaries = feature_summaries or [None] * len(obs_list)
    scores = [_urgency_score(obs, s) for obs, s in zip(obs_list, summaries)]

    actions: List[int] = []
    for obs, summary, sc in zip(obs_list, summaries, scores):
        act = baseline_agent(obs, summary)
        if sc < 0.38:
            act = IGNORE
        actions.append(act)

    # Differentiate: if the ward has a clear leader above borderline threshold,
    # make sure it is at least VERIFY (or ALERT if significantly above peers).
    if scores:
        top_idx = max(range(len(scores)), key=lambda i: scores[i])
        others = [scores[i] for i in range(len(scores)) if i != top_idx]
        peer_max = max(others) if others else 0.0
        if scores[top_idx] >= 0.85 and scores[top_idx] - peer_max >= 0.25:
            actions[top_idx] = ALERT
        elif scores[top_idx] >= 0.45 and actions[top_idx] == IGNORE:
            actions[top_idx] = VERIFY

    return actions
