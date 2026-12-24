"""Actor-critic neural architectures: Frame-stacked MLP and Equivariant DeepSets."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def _ortho_init(module: nn.Module, std: float = np.sqrt(2.0), bias: float = 0.0) -> nn.Module:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, std)
        nn.init.constant_(module.bias, bias)
    return module


class FrameStackedMLPActorCritic(nn.Module):
    """Actor-critic MLP over frame-stacked causal features for single-patient tasks."""

    def __init__(
        self,
        obs_dim: int,
        num_actions: int = 3,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim

        self.actor = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, num_actions), std=0.01),
        )
        self.critic = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (logits [B, A], value [B])."""
        logits = self.actor(obs)
        value = self.critic(obs).squeeze(-1)
        return logits, value

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = logits.argmax(dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value


class DeepSetsTriageActorCritic(nn.Module):
    """
    Strictly permutation-equivariant DeepSets actor-critic for N-patient triage.

    Wiring:
      1. Shared per-patient encoder: ``h_i = phi(x_i)`` for every patient i.
      2. Symmetric leave-one-out ward pool: ``c_i = [mean_{j!=i}(h_j), max_{j!=i}(h_j)]``.
      3. Shared 3-logit policy head: ``logits_i = pi([h_i, c_i])`` (NO flattening,
         NO 12-output linear layer!).
      4. Permutation-invariant critic: ``V(x) = v([mean_i(h_i), max_i(h_i)])``.
    """

    def __init__(
        self,
        patient_obs_dim: int,
        num_actions: int = 3,
        hidden_dim: int = 96,
    ) -> None:
        super().__init__()
        self.patient_obs_dim = patient_obs_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim

        self.encoder = nn.Sequential(
            _ortho_init(nn.Linear(patient_obs_dim, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
        )
        # Input is [h_i, mean_{j!=i}(h_j), max_{j!=i}(h_j)] -> 3 * hidden_dim.
        self.policy_head = nn.Sequential(
            _ortho_init(nn.Linear(3 * hidden_dim, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, num_actions), std=0.01),
        )
        # Input is [mean_i(h_i), max_i(h_i)] -> 2 * hidden_dim.
        self.value_head = nn.Sequential(
            _ortho_init(nn.Linear(2 * hidden_dim, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def _leave_one_out_pool(self, h: torch.Tensor) -> torch.Tensor:
        """
        Pool embeddings of the *other* patients (j != i) symmetrically via
        [mean, max] so each patient compares itself against peers without
        depending on patient slot order. Shape: [B, N, H] -> [B, N, 2H].
        """
        bsz, n_patients, h_dim = h.shape
        if n_patients == 1:
            zeros = torch.zeros_like(h)
            return torch.cat([zeros, zeros], dim=-1)

        total_sum = h.sum(dim=1, keepdim=True)  # [B, 1, H]
        loo_mean = (total_sum - h) / float(n_patients - 1)

        # Masked leave-one-out max across dim=1 without in-place mutation.
        eye = torch.eye(n_patients, device=h.device, dtype=torch.bool).view(1, n_patients, n_patients, 1)
        h_expanded = h.unsqueeze(1).expand(bsz, n_patients, n_patients, h_dim)  # [B, target_i, source_j, H]
        masked = h_expanded.masked_fill(eye, -1e9)
        loo_max = masked.max(dim=2).values  # [B, N, H]
        return torch.cat([loo_mean, loo_max], dim=-1)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """obs: [B, N, D] -> returns (logits [B, N, A], value [B])."""
        h = self.encoder(obs)  # [B, N, H]
        ctx = self._leave_one_out_pool(h)  # [B, N, 2H]
        logits = self.policy_head(torch.cat([h, ctx], dim=-1))  # [B, N, A]

        global_mean = h.mean(dim=1)  # [B, H]
        global_max = h.max(dim=1).values  # [B, H]
        value = self.value_head(torch.cat([global_mean, global_max], dim=-1)).squeeze(-1)  # [B]
        return logits, value

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = logits.argmax(dim=-1) if deterministic else dist.sample()
        # Joint log-prob and entropy summed across independent per-patient heads.
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return action, log_prob, entropy, value
