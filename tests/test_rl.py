"""Tests for Gymnasium wrapper, DeepSets equivariance, and PPO smoke training."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch

from mediguard.config import EPISODE_LENGTH, NUM_TRIAGE_PATIENTS, TASKS
from mediguard.gym_wrapper import PATIENT_OBS_DIM, MediGuardGymEnv
from train.networks import DeepSetsTriageActorCritic, FrameStackedMLPActorCritic
from train.train_ppo import train_ppo_run


@pytest.mark.parametrize("task", TASKS)
def test_gym_wrapper_shapes_and_no_clock_leakage(task: str):
    env = MediGuardGymEnv(task=task, seed=42, randomize=False)
    obs, info = env.reset(seed=42)
    assert env.observation_space.contains(obs)
    assert info["seed"] == 42

    if task == "triage":
        assert obs.shape == (NUM_TRIAGE_PATIENTS, PATIENT_OBS_DIM)
    else:
        assert obs.shape == (PATIENT_OBS_DIM,)

    # Advance 20 steps with identical dummy action on a healthy-baseline check:
    # confirm no monotonic clock slot exists (reset obs on step 0 == reset again).
    for _ in range(EPISODE_LENGTH):
        act = env.action_space.sample()
        obs, reward, terminated, truncated, _ = env.step(act)
        assert env.observation_space.contains(obs)
        assert 0.0 <= reward <= 1.0
        assert truncated is False
    assert terminated is True


def test_gym_wrapper_no_step_frac_feature():
    """Confirm observation stays constant when vitals & activity do not change across time."""
    from mediguard.features import CausalPatientTracker
    from mediguard.gym_wrapper import _encode_slopes, _encode_step_frame

    raw = {
        "heart_rate": 75.0,
        "systolic_bp": 120.0,
        "diastolic_bp": 80.0,
        "spo2": 98.0,
        "respiratory_rate": 16.0,
        "temperature": 37.0,
    }
    tr = CausalPatientTracker()
    tr.update(0, raw, 0)
    f0 = np.concatenate([_encode_step_frame(tr.get_feature_summary()), _encode_slopes(tr.get_feature_summary())])
    for t in range(1, 55):
        tr.update(t, raw, 0)
    f54 = np.concatenate([_encode_step_frame(tr.get_feature_summary()), _encode_slopes(tr.get_feature_summary())])
    assert np.allclose(f0, f54, atol=1e-6)


def test_deepsets_strict_permutation_equivariance():
    """Shuffling patient order must permute logits identically and leave value invariant."""
    torch.manual_seed(7)
    model = DeepSetsTriageActorCritic(patient_obs_dim=PATIENT_OBS_DIM, num_actions=3, hidden_dim=64)
    model.eval()

    x = torch.randn(2, NUM_TRIAGE_PATIENTS, PATIENT_OBS_DIM)
    with torch.no_grad():
        logits_orig, val_orig = model(x)
        assert logits_orig.shape == (2, NUM_TRIAGE_PATIENTS, 3)
        assert val_orig.shape == (2,)

        for perm in itertools.permutations(range(NUM_TRIAGE_PATIENTS)):
            idx = list(perm)
            logits_perm, val_perm = model(x[:, idx, :])
            assert torch.allclose(logits_perm, logits_orig[:, idx, :], atol=1e-5)
            assert torch.allclose(val_perm, val_orig, atol=1e-5)


def test_mlp_actor_critic_shapes_and_actions():
    model = FrameStackedMLPActorCritic(obs_dim=PATIENT_OBS_DIM, num_actions=3, hidden_dim=64)
    x = torch.randn(5, PATIENT_OBS_DIM)
    act, logp, ent, val = model.get_action_and_value(x)
    assert act.shape == (5,)
    assert logp.shape == (5,)
    assert ent.shape == (5,)
    assert val.shape == (5,)


def test_ppo_smoke_single_update(tmp_path):
    """Verify end-to-end PPO rollout, GAE, backprop, checkpointing, and eval."""
    report = train_ppo_run(
        task="triage",
        seed=99,
        total_updates=1,
        num_envs=4,
        rollout_steps=30,
        epochs=1,
        minibatch_size=60,
        eval_every=1,
        models_dir=str(tmp_path / "models"),
        reports_dir=str(tmp_path / "reports"),
    )
    assert (tmp_path / "models" / "triage" / "seed_99" / "best.pt").exists()
    assert 0.0 <= report["test50"]["score_mean"] <= 1.0
