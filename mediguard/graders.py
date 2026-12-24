"""Unified task graders with aligned 3-action Task 2 and tie-aware NDCG@4."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from mediguard.config import (
    DET_BORDERLINE_WEIGHT,
    DET_DELAY_WINDOW,
    DET_EMERGENCY_WEIGHT,
    DET_FALSE_ALARM_CAP,
    DET_FALSE_ALARM_SLOPE,
    DET_FALSE_ALARM_THRESHOLD,
    DET_MIN_EPISODE_LEN,
    DET_SEARCH_GRACE,
    TRIAGE_CONC_CAP,
    TRIAGE_CONC_SLOPE,
    TRIAGE_CONC_THRESHOLD,
    TRIAGE_F1_WEIGHT,
    TRIAGE_HESIT_CAP,
    TRIAGE_HESIT_SLOPE,
    TRIAGE_HESIT_THRESHOLD,
    TRIAGE_MAX_LAG,
    TRIAGE_NDCG_WEIGHT,
    TRIAGE_RESP_WEIGHT,
)
from mediguard.reward import Action, PatientCondition

# ------------------------------------------------------------------ #
# Task 1: Suppression (Easy)                                         #
# ------------------------------------------------------------------ #


def grade_suppression_detailed(stats: Dict) -> Dict:
    """F1 harmonic mean of sensitivity and specificity; preserves VERIFY on BORDERLINE."""
    action_history: List[Action] = stats["action_history"]
    condition_history: List[PatientCondition] = stats["condition_history"]
    total_steps: int = stats["total_steps"]

    if total_steps == 0:
        return {
            "score": 0.0,
            "f1": 0.0,
            "sensitivity": 0.0,
            "specificity": 0.0,
            "tp": 0.0,
            "fn": 0.0,
            "tn": 0.0,
            "fp": 0.0,
        }

    tp = fn = tn = fp = 0.0

    for action, condition in zip(action_history, condition_history):
        if condition == PatientCondition.EMERGENCY:
            if action == Action.ALERT:
                tp += 1.0
            elif action == Action.VERIFY:
                tp += 0.5
                fn += 0.5
            else:
                fn += 1.0
        elif condition == PatientCondition.BORDERLINE:
            # Align with REWARD_TABLE: VERIFY is ideal on BORDERLINE.
            if action == Action.VERIFY:
                tn += 1.0
            elif action == Action.IGNORE:
                tn += 0.5
                fp += 0.5
            else:  # ALERT on borderline
                tn += 0.7
                fp += 0.3
        else:  # STABLE
            if action == Action.IGNORE:
                tn += 1.0
            elif action == Action.ALERT:
                fp += 1.0
            else:  # VERIFY on stable
                fp += 0.7
                tn += 0.3

    total_em = tp + fn
    total_non_em = tn + fp
    specificity = tn / total_non_em if total_non_em > 0 else 1.0

    if total_em == 0:
        score = max(0.0, min(1.0, specificity))
        return {
            "score": score,
            "f1": score,
            "sensitivity": 1.0,
            "specificity": specificity,
            "tp": tp,
            "fn": fn,
            "tn": tn,
            "fp": fp,
        }

    sensitivity = tp / total_em
    f1 = (2.0 * sensitivity * specificity / (sensitivity + specificity)) if (sensitivity + specificity) > 0 else 0.0
    score = max(0.0, min(1.0, f1))
    return {
        "score": score,
        "f1": f1,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
    }


def grade_suppression(stats: Dict) -> float:
    return float(grade_suppression_detailed(stats)["score"])


# ------------------------------------------------------------------ #
# Task 2: Deterioration (Medium)                                     #
# ------------------------------------------------------------------ #


def _find_deterioration_episodes(
    condition_history: List[PatientCondition],
) -> List[Tuple[int, int, Optional[int]]]:
    """
    Return contiguous non-STABLE runs of length >= DET_MIN_EPISODE_LEN as
    ``(borderline_onset, end, emergency_onset)`` tuples.
    """
    episodes: List[Tuple[int, int, Optional[int]]] = []
    onset: Optional[int] = None
    run_len = 0

    for i, condition in enumerate(condition_history):
        if condition in (PatientCondition.BORDERLINE, PatientCondition.EMERGENCY):
            if onset is None:
                onset = i
            run_len += 1
        else:
            if onset is not None and run_len >= DET_MIN_EPISODE_LEN:
                end = onset + run_len - 1
                em_onset = next(
                    (t for t in range(onset, end + 1) if condition_history[t] == PatientCondition.EMERGENCY),
                    None,
                )
                episodes.append((onset, end, em_onset))
            onset = None
            run_len = 0

    if onset is not None and run_len >= DET_MIN_EPISODE_LEN:
        end = onset + run_len - 1
        em_onset = next(
            (t for t in range(onset, end + 1) if condition_history[t] == PatientCondition.EMERGENCY),
            None,
        )
        episodes.append((onset, end, em_onset))

    return episodes


def grade_deterioration_detailed(stats: Dict) -> Dict:
    """
    Two-term onset-delay scorer aligned with REWARD_TABLE (VERIFY stays optimal
    on BORDERLINE, ALERT stays optimal on EMERGENCY) with strict causal onset
    window filtering:
      - ``borderline_detect`` (40%): first VERIFY/ALERT at ``step >= borderline_onset``
      - ``emergency_escalate`` (60%): first ALERT at ``step >= emergency_onset``
      - minus false-alarm penalty if ALERT rate on STABLE exceeds 8%.
    """
    action_history: List[Action] = stats["action_history"]
    condition_history: List[PatientCondition] = stats["condition_history"]
    total_steps: int = stats["total_steps"]

    empty = {
        "score": 0.0,
        "borderline_detect": 0.0,
        "emergency_escalate": 0.0,
        "delay_borderline": None,
        "delay_emergency": None,
        "false_alarm_rate": 0.0,
        "false_alarm_penalty": 0.0,
        "episodes": 0,
    }
    if total_steps == 0:
        return empty

    episodes = _find_deterioration_episodes(condition_history)

    # False-alarm penalty applies across STABLE steps regardless of episodes.
    stable_steps = sum(1 for c in condition_history if c == PatientCondition.STABLE)
    false_alerts = sum(
        1
        for a, c in zip(action_history, condition_history)
        if c == PatientCondition.STABLE and a == Action.ALERT
    )
    false_alarm_rate = false_alerts / stable_steps if stable_steps > 0 else 0.0
    false_alarm_penalty = 0.0
    if false_alarm_rate > DET_FALSE_ALARM_THRESHOLD:
        false_alarm_penalty = min(
            DET_FALSE_ALARM_CAP,
            (false_alarm_rate - DET_FALSE_ALARM_THRESHOLD) * DET_FALSE_ALARM_SLOPE,
        )

    if not episodes:
        abnormal_steps = sum(1 for c in condition_history if c != PatientCondition.STABLE)
        if abnormal_steps == 0:
            base = max(0.0, min(1.0, 0.5 - false_alarm_penalty))
        else:
            responded = sum(
                1
                for a, c in zip(action_history, condition_history)
                if c != PatientCondition.STABLE and a == Action.ALERT
            )
            base = max(0.0, min(0.35, responded / abnormal_steps) - false_alarm_penalty)
        empty["score"] = base
        empty["false_alarm_rate"] = false_alarm_rate
        empty["false_alarm_penalty"] = false_alarm_penalty
        return empty

    b_scores: List[float] = []
    e_scores: List[float] = []
    b_delays: List[int] = []
    e_delays: List[int] = []
    ep_scores: List[float] = []

    for b_onset, end, em_onset in episodes:
        search_end = min(end + DET_SEARCH_GRACE + 1, total_steps, len(action_history))

        # Strictly filter to step >= borderline_onset.
        first_early = next(
            (
                t
                for t in range(b_onset, search_end)
                if action_history[t] in (Action.VERIFY, Action.ALERT)
            ),
            None,
        )
        if first_early is None:
            b_score = 0.0
        else:
            delay_b = first_early - b_onset
            b_delays.append(delay_b)
            b_score = max(0.0, 1.0 - delay_b / DET_DELAY_WINDOW)
        b_scores.append(b_score)

        if em_onset is not None:
            # Strictly filter to step >= emergency_onset.
            first_alert = next(
                (
                    t
                    for t in range(em_onset, search_end)
                    if action_history[t] == Action.ALERT
                ),
                None,
            )
            if first_alert is None:
                e_score = 0.0
            else:
                delay_e = first_alert - em_onset
                e_delays.append(delay_e)
                e_score = max(0.0, 1.0 - delay_e / DET_DELAY_WINDOW)
            e_scores.append(e_score)
            ep_scores.append(DET_BORDERLINE_WEIGHT * b_score + DET_EMERGENCY_WEIGHT * e_score)
        else:
            ep_scores.append(b_score)

    detection_score = sum(ep_scores) / len(ep_scores)
    score = max(0.0, min(1.0, detection_score - false_alarm_penalty))

    return {
        "score": score,
        "borderline_detect": sum(b_scores) / len(b_scores) if b_scores else 0.0,
        "emergency_escalate": sum(e_scores) / len(e_scores) if e_scores else 0.0,
        "delay_borderline": (sum(b_delays) / len(b_delays)) if b_delays else None,
        "delay_emergency": (sum(e_delays) / len(e_delays)) if e_delays else None,
        "false_alarm_rate": false_alarm_rate,
        "false_alarm_penalty": false_alarm_penalty,
        "episodes": len(episodes),
    }


def grade_deterioration(stats: Dict) -> float:
    return float(grade_deterioration_detailed(stats)["score"])


# ------------------------------------------------------------------ #
# Task 3: Triage (Hard)                                              #
# ------------------------------------------------------------------ #

URGENCY_WEIGHT: Dict[PatientCondition, float] = {
    PatientCondition.EMERGENCY: 1.0,
    PatientCondition.BORDERLINE: 0.25,
    PatientCondition.STABLE: 0.0,
}

ACTION_VALUE: Dict[Action, int] = {
    Action.ALERT: 2,
    Action.VERIFY: 1,
    Action.IGNORE: 0,
}


def compute_tie_aware_ndcg(
    true_relevance: List[float],
    predicted_relevance: List[float],
    tol: float = 1e-9,
) -> float:
    """
    Compute expected NDCG averaging uniformly across tied predicted-relevance
    groups so patient slot index order never leaks free score.
    """
    n = len(true_relevance)
    if n == 0:
        return 0.0

    ideal_sorted = sorted(true_relevance, reverse=True)
    idcg = sum(rel / math.log2(rank + 2) for rank, rel in enumerate(ideal_sorted))
    if idcg <= 0.0:
        return 1.0

    order = sorted(range(n), key=lambda i: predicted_relevance[i], reverse=True)
    dcg = 0.0
    pos = 0
    while pos < n:
        end = pos + 1
        while end < n and abs(predicted_relevance[order[end]] - predicted_relevance[order[pos]]) <= tol:
            end += 1
        avg_discount = sum(1.0 / math.log2(r + 2) for r in range(pos, end)) / (end - pos)
        for idx in order[pos:end]:
            dcg += true_relevance[idx] * avg_discount
        pos = end

    return max(0.0, min(1.0, dcg / idcg))


def _compute_responsiveness(stats_list: List[Dict]) -> float:
    lag_scores: List[float] = []
    for stats in stats_list:
        conditions = stats["condition_history"]
        actions = stats["action_history"]
        n = len(conditions)
        for t in range(1, n):
            prev_ok = conditions[t - 1] in (PatientCondition.STABLE, PatientCondition.BORDERLINE)
            curr_bad = conditions[t] == PatientCondition.EMERGENCY
            if not (prev_ok and curr_bad):
                continue

            first_lag = next(
                (lag for lag in range(min(TRIAGE_MAX_LAG, n - t)) if actions[t + lag] == Action.ALERT),
                None,
            )
            lag_scores.append(0.0 if first_lag is None else math.exp(-0.35 * first_lag))

    if not lag_scores:
        return 0.5
    return sum(lag_scores) / len(lag_scores)


def grade_triage_detailed(stats_list: List[Dict]) -> Dict:
    """Composite triage grader: tie-aware NDCG@N + ALERT-F1 + responsiveness - penalties."""
    if not stats_list or len(stats_list) < 2:
        return {
            "score": 0.0,
            "ndcg": 0.0,
            "f1": 0.0,
            "responsiveness": 0.0,
            "concentration_penalty": 0.0,
            "hesitation_penalty": 0.0,
            "true_urgency": [],
            "predicted_urgency": [],
        }

    total_steps = max(1, stats_list[0]["total_steps"])

    true_urgency = [
        sum(URGENCY_WEIGHT[c] for c in s["condition_history"]) / total_steps
        for s in stats_list
    ]
    predicted_urgency = [
        (sum(ACTION_VALUE[a] for a in s["action_history"]) / len(s["action_history"]) / 2.0)
        if s["action_history"]
        else 0.0
        for s in stats_list
    ]

    ndcg = compute_tie_aware_ndcg(true_urgency, predicted_urgency)

    tp = fp = fn = 0
    total_em_steps = 0
    verify_on_em = 0
    for s in stats_list:
        for action, condition in zip(s["action_history"], s["condition_history"]):
            is_em = condition == PatientCondition.EMERGENCY
            is_alert = action == Action.ALERT
            if is_em:
                total_em_steps += 1
                if action == Action.VERIFY:
                    verify_on_em += 1
            if is_em and is_alert:
                tp += 1
            elif not is_em and is_alert:
                fp += 1
            elif is_em and not is_alert:
                fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    responsiveness = _compute_responsiveness(stats_list)

    # Penalize applying identical actions only on steps where patients actually
    # differ in condition (ignoring 4 genuinely STABLE patients is correct).
    differentiable_steps = 0
    uniform_steps = 0
    for t in range(total_steps):
        step_conds = [s["condition_history"][t] for s in stats_list if t < len(s["condition_history"])]
        step_actions = [s["action_history"][t].value for s in stats_list if t < len(s["action_history"])]
        if step_conds and len(set(step_conds)) > 1:
            differentiable_steps += 1
            if step_actions and len(set(step_actions)) == 1:
                uniform_steps += 1
    uniformity_rate = (uniform_steps / differentiable_steps) if differentiable_steps > 0 else 0.0
    concentration_penalty = (
        min(TRIAGE_CONC_CAP, (uniformity_rate - TRIAGE_CONC_THRESHOLD) * TRIAGE_CONC_SLOPE)
        if uniformity_rate > TRIAGE_CONC_THRESHOLD
        else 0.0
    )

    hesitation_penalty = 0.0
    if total_em_steps > 0:
        hesitation_rate = verify_on_em / total_em_steps
        if hesitation_rate > TRIAGE_HESIT_THRESHOLD:
            hesitation_penalty = min(
                TRIAGE_HESIT_CAP,
                (hesitation_rate - TRIAGE_HESIT_THRESHOLD) * TRIAGE_HESIT_SLOPE,
            )

    score = max(
        0.0,
        min(
            1.0,
            TRIAGE_NDCG_WEIGHT * ndcg
            + TRIAGE_F1_WEIGHT * f1
            + TRIAGE_RESP_WEIGHT * responsiveness
            - concentration_penalty
            - hesitation_penalty,
        ),
    )

    return {
        "score": score,
        "ndcg": ndcg,
        "f1": f1,
        "responsiveness": responsiveness,
        "concentration_penalty": concentration_penalty,
        "hesitation_penalty": hesitation_penalty,
        "true_urgency": true_urgency,
        "predicted_urgency": predicted_urgency,
    }


def grade_triage(stats_list: List[Dict]) -> float:
    return float(grade_triage_detailed(stats_list)["score"])
