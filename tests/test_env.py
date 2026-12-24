"""Unit and alignment tests for MediGuard-AI Phase 1."""

from __future__ import annotations

import itertools

import pytest
from fastapi.testclient import TestClient

from agents.baseline import baseline_agent, triage_baseline
from mediguard.config import EPISODE_LENGTH, TASKS
from mediguard.env import MediGuardEnv, ObservationModel
from mediguard.features import CausalPatientTracker
from mediguard.graders import (
    compute_tie_aware_ndcg,
    grade_deterioration_detailed,
)
from mediguard.reward import Action, PatientCondition, REWARD_TABLE, RewardFunction
from mediguard.simulator import PatientSimulator
from server.app import app, demo_reset, demo_step


def _optimal_action_for(cond: PatientCondition) -> int:
    if cond == PatientCondition.EMERGENCY:
        return Action.ALERT.value
    if cond == PatientCondition.BORDERLINE:
        return Action.VERIFY.value
    return Action.IGNORE.value


def _run_true_step_oracle(task: str, seed: int = 42, randomize: bool = False):
    """
    Runs an omniscient oracle that knows the exact condition of the current
    step (i.e. matches ``REWARD_TABLE`` argmax at every single step t).
    """
    env = MediGuardEnv(task=task, seed=seed, randomize=randomize)
    env.reset()
    total_r = 0.0
    done = False
    while not done:
        # Step with placeholder first? Better: compute exact condition via reward lookup
        # on a cloned step sequence using a second identical env.
        probe = MediGuardEnv(task=task, seed=seed, randomize=randomize)
        probe.reset()
        target_actions = []
        for _ in range(env.episode_length):
            probe.step([0, 0, 0, 0] if probe.is_triage else 0)
            conds = probe.get_ground_truth_conditions()
            if isinstance(conds, list):
                target_actions.append([_optimal_action_for(c) for c in conds])
            else:
                target_actions.append(_optimal_action_for(conds))
        for act in target_actions:
            _, r, done, _ = env.step(act)
            total_r += r
        break
    return total_r, env.get_task_metrics()


def _run_constant(task: str, action: int, seed: int = 42, randomize: bool = False):
    env = MediGuardEnv(task=task, seed=seed, randomize=randomize)
    env.reset()
    total_r = 0.0
    done = False
    while not done:
        act = [action] * 4 if env.is_triage else action
        _, r, done, _ = env.step(act)
        total_r += r
    return total_r, env.get_task_metrics()


# ------------------------------------------------------------------ #
# Core env, reproducibility, schema & randomization                  #
# ------------------------------------------------------------------ #


@pytest.mark.parametrize("task", TASKS)
def test_reproducibility_and_schema(task: str):
    env1 = MediGuardEnv(task=task, seed=42, randomize=False)
    env2 = MediGuardEnv(task=task, seed=42, randomize=False)
    obs1 = env1.reset()
    obs2 = env2.reset()
    assert obs1 == obs2

    for step in range(1, EPISODE_LENGTH + 1):
        act = [step % 3, 0, 1, 2] if task == "triage" else (step % 3)
        o1, r1, d1, i1 = env1.step(act)
        o2, r2, d2, i2 = env2.step(act)
        assert o1 == o2
        assert r1 == r2
        assert d1 == d2
        assert i1["step"] == step
        assert d1 == (step == EPISODE_LENGTH)
        items = o1 if isinstance(o1, list) else [o1]
        for item in items:
            ObservationModel(**item)

    assert env1.state()["step"] == EPISODE_LENGTH
    assert env1.state()["done"] is True


def test_domain_randomization_varies_events():
    starts = set()
    windows = set()
    orders = set()
    for seed in range(100, 125):
        det = MediGuardEnv(task="deterioration", seed=seed, randomize=True)
        det.reset()
        starts.add(det._sims[0].deterioration_start_time)  # noqa: SLF001

        sup = MediGuardEnv(task="suppression", seed=seed, randomize=True)
        sup.reset()
        windows.add(sup._sims[0].crisis_window)  # noqa: SLF001

        tri = MediGuardEnv(task="triage", seed=seed, randomize=True)
        tri.reset()
        orders.add(tuple(tri._patient_types))  # noqa: SLF001

    assert len(starts) > 5
    assert len(windows) > 5
    assert len(orders) > 5


def test_hypertensive_single_clean_crisis_window():
    sim = PatientSimulator(patient_type="hypertensive", seed=42, randomize=False)
    assert sim.crisis_window == (38, 45)
    em_steps = []
    env = MediGuardEnv(task="suppression", seed=42, randomize=False)
    env.reset()
    for t in range(1, EPISODE_LENGTH + 1):
        obs, _, _, _ = env.step(0)
        cond = env.get_ground_truth_conditions()
        if cond == PatientCondition.EMERGENCY:
            em_steps.append(t)
    assert em_steps == list(range(38, 46))


# ------------------------------------------------------------------ #
# Causality & label-free rolling median baseline                     #
# ------------------------------------------------------------------ #


def test_causal_tracker_no_future_leakage():
    base_vitals = {
        "heart_rate": 75.0,
        "systolic_bp": 120.0,
        "diastolic_bp": 80.0,
        "spo2": 98.0,
        "respiratory_rate": 16.0,
        "temperature": 37.0,
    }
    extreme_vitals = {
        "heart_rate": 185.0,
        "systolic_bp": 210.0,
        "diastolic_bp": 120.0,
        "spo2": 75.0,
        "respiratory_rate": 38.0,
        "temperature": 41.0,
    }
    tr_a = CausalPatientTracker()
    tr_b = CausalPatientTracker()

    seq_a = [base_vitals] * 10 + [base_vitals] * 5
    seq_b = [base_vitals] * 10 + [extreme_vitals] * 5

    for t in range(10):
        obs_a = tr_a.update(t, seq_a[t], 0)
        obs_b = tr_b.update(t, seq_b[t], 0)
        assert obs_a == obs_b
        assert tr_a.get_feature_summary()["baseline_delta"] == tr_b.get_feature_summary()["baseline_delta"]

    # After 1 extreme step, rolling median stays anchored to baseline (robust to single spike).
    tr_a.update(10, base_vitals, 0)
    obs_spike = tr_b.update(10, extreme_vitals, 0)
    assert obs_spike["baseline_delta"] > 0.4


# ------------------------------------------------------------------ #
# Reward semantics (VERIFY preserved, false-alarm-only fatigue)      #
# ------------------------------------------------------------------ #


def test_reward_table_preserves_all_three_actions():
    for act_id in (0, 1, 2, 3, 4):
        rf_i, rf_v, rf_a = RewardFunction(), RewardFunction(), RewardFunction()
        assert (
            rf_i.compute(Action.IGNORE, PatientCondition.STABLE, act_id)
            > rf_v.compute(Action.VERIFY, PatientCondition.STABLE, act_id)
            > rf_a.compute(Action.ALERT, PatientCondition.STABLE, act_id)
        )

    assert (
        REWARD_TABLE[Action.VERIFY][PatientCondition.BORDERLINE]
        > REWARD_TABLE[Action.ALERT][PatientCondition.BORDERLINE]
        > REWARD_TABLE[Action.IGNORE][PatientCondition.BORDERLINE]
    )
    assert (
        REWARD_TABLE[Action.ALERT][PatientCondition.EMERGENCY]
        > REWARD_TABLE[Action.VERIFY][PatientCondition.EMERGENCY]
        > REWARD_TABLE[Action.IGNORE][PatientCondition.EMERGENCY]
    )


def test_alarm_fatigue_only_penalizes_false_alerts():
    # 20 consecutive TRUE alerts during emergency -> no fatigue penalty.
    rf_true = RewardFunction()
    rewards_true = [rf_true.compute(Action.ALERT, PatientCondition.EMERGENCY, 0) for _ in range(20)]
    assert all(r == pytest.approx(1.0) for r in rewards_true)

    # 7 FALSE alerts during stable -> negative penalty never softened, subsequent positive reward scaled 0.6x.
    rf_false = RewardFunction()
    false_rewards = [rf_false.compute(Action.ALERT, PatientCondition.STABLE, 0) for _ in range(7)]
    assert all(r == pytest.approx(-0.5) for r in false_rewards)
    post_fatigue_true = rf_false.compute(Action.ALERT, PatientCondition.EMERGENCY, 0)
    assert post_fatigue_true == pytest.approx(0.6)


# ------------------------------------------------------------------ #
# Task 2 strict causal onset window & oracle alignment               #
# ------------------------------------------------------------------ #


def test_task2_stray_stable_alert_scores_zero():
    conditions = (
        [PatientCondition.STABLE] * 30
        + [PatientCondition.BORDERLINE] * 10
        + [PatientCondition.EMERGENCY] * 20
    )
    actions = [Action.IGNORE] * 60
    actions[5] = Action.ALERT  # stray alert during STABLE

    stats = {
        "total_steps": 60,
        "action_history": actions,
        "condition_history": conditions,
    }
    res = grade_deterioration_detailed(stats)
    assert res["borderline_detect"] == 0.0
    assert res["emergency_escalate"] == 0.0
    assert res["score"] == 0.0

    # Same check for stray VERIFY during STABLE.
    actions_v = [Action.IGNORE] * 60
    actions_v[12] = Action.VERIFY
    res_v = grade_deterioration_detailed(
        {"total_steps": 60, "action_history": actions_v, "condition_history": conditions}
    )
    assert res_v["score"] == 0.0


def test_task2_verify_only_capped_at_40_percent():
    conditions = (
        [PatientCondition.STABLE] * 30
        + [PatientCondition.BORDERLINE] * 10
        + [PatientCondition.EMERGENCY] * 20
    )
    actions = [Action.IGNORE] * 30 + [Action.VERIFY] * 30
    res = grade_deterioration_detailed(
        {"total_steps": 60, "action_history": actions, "condition_history": conditions}
    )
    assert res["borderline_detect"] == pytest.approx(1.0)
    assert res["emergency_escalate"] == pytest.approx(0.0)
    assert res["score"] == pytest.approx(0.40)


@pytest.mark.parametrize("task", TASKS)
def test_oracle_reward_and_grader_alignment(task: str):
    oracle_r, oracle_m = _run_true_step_oracle(task, seed=42)
    ig_r, ig_m = _run_constant(task, Action.IGNORE.value, seed=42)
    ve_r, ve_m = _run_constant(task, Action.VERIFY.value, seed=42)
    al_r, al_m = _run_constant(task, Action.ALERT.value, seed=42)

    assert oracle_r > ig_r
    assert oracle_r > ve_r
    assert oracle_r > al_r

    assert oracle_m["score"] >= 0.99
    assert oracle_m["score"] > ig_m["score"]
    assert oracle_m["score"] > ve_m["score"]
    assert oracle_m["score"] > al_m["score"]


# ------------------------------------------------------------------ #
# Task 3 tie-aware NDCG@4 permutation invariance                     #
# ------------------------------------------------------------------ #


def test_tie_aware_ndcg_is_permutation_invariant():
    true_rels = [0.0, 0.1, 0.4, 0.0]
    tied_preds = [0.5, 0.5, 0.5, 0.5]
    scores = [
        compute_tie_aware_ndcg(
            [true_rels[i] for i in perm],
            [tied_preds[i] for i in perm],
        )
        for perm in itertools.permutations(range(4))
    ]
    assert all(s == pytest.approx(scores[0], abs=1e-9) for s in scores)

    mixed_preds = [0.2, 0.2, 0.9, 0.0]
    mixed_scores = [
        compute_tie_aware_ndcg(
            [true_rels[i] for i in perm],
            [mixed_preds[i] for i in perm],
        )
        for perm in itertools.permutations(range(4))
    ]
    assert all(s == pytest.approx(mixed_scores[0], abs=1e-9) for s in mixed_scores)


# ------------------------------------------------------------------ #
# Rule-based baseline smoke test                                     #
# ------------------------------------------------------------------ #


@pytest.mark.parametrize("task", TASKS)
def test_baseline_runs_cleanly(task: str):
    env = MediGuardEnv(task=task, seed=42)
    obs = env.reset()
    done = False
    while not done:
        summaries = env.get_feature_summary()
        if task == "triage":
            act = triage_baseline(obs, summaries)
        else:
            act = baseline_agent(obs, summaries)
        obs, reward, done, _ = env.step(act)
        assert 0.0 <= reward <= 1.0
    score = env.get_task_metrics()["score"]
    assert 0.0 <= score <= 1.0


# ------------------------------------------------------------------ #
# FastAPI REST endpoints                                             #
# ------------------------------------------------------------------ #


@pytest.mark.parametrize("task", TASKS)
def test_rest_api_lifecycle(task: str):
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.post("/reset", json={"task": "invalid"}).status_code == 400

    r_reset = client.post("/reset", json={"task": task, "seed": 42})
    assert r_reset.status_code == 200
    obs = r_reset.json()["observation"]
    assert isinstance(obs, list) == (task == "triage")

    action = [0, 1, 2, 0] if task == "triage" else 1
    r_step = client.post("/step", json={"action": action})
    assert r_step.status_code == 200
    data = r_step.json()
    assert 0.0 <= data["reward"] <= 1.0
    assert data["info"]["step"] == 1

    r_state = client.get("/state")
    assert r_state.status_code == 200
    assert r_state.json()["step"] == 1

    r_score = client.get("/score")
    assert r_score.status_code == 200
    assert r_score.json()["task"] == task
    assert 0.0 <= r_score.json()["scores"][task] <= 1.0


@pytest.mark.parametrize("task", TASKS)
def test_gradio_demo_callbacks_no_crash(task: str):
    """Regression test: triage demo_step previously crashed with AttributeError."""
    reset_out = demo_reset(task, 42, "Rule-Based")
    assert "READY" in reset_out[0]
    step_out = demo_step("1 — VERIFY", "1,0,2,0", "Rule-Based")
    assert "Step 1/" in step_out[0]

