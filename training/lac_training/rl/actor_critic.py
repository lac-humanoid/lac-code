"""Teacher-student actor-critic of LAC.

One module with two actor paths that share the layout ``actor(cat(policy_obs, latent))``:

* teacher: ``latent = encoder_priv(priv_obs)``, the privileged encoder;
* student: ``latent = adapt_module(policy history)``, the adaptation module, which is trained
  to reproduce the encoder's latent from what the robot can observe.

The critic sees ``cat(policy_obs, priv_obs, priv_critic_obs)``.

The deployed policy is the student path: ``act_inference(policy_obs, policy_hist_obs=...)``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from rsl_rl.networks.normalization import EmpiricalNormalization

from .history import deinterleave_history


def _build_mlp(input_dim: int, output_dim: int, hidden_dims: list[int]) -> nn.Sequential:
    """MLP of ``Linear -> LayerNorm -> Mish`` blocks with a linear output layer."""
    layers: list[nn.Module] = []
    prev = input_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.LayerNorm(h))
        layers.append(nn.Mish())
        prev = h
    layers.append(nn.Linear(prev, output_dim))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """Action-mean MLP and a state-independent standard deviation per action.

    The standard deviation is a parameter of this module (not of the parent), so that wrapping
    the actor in ``DistributedDataParallel`` covers it. ``forward`` returns ``(mean, std)``
    with ``std`` broadcast to the shape of ``mean``.
    """

    def __init__(self, input_dim: int, action_dim: int, hidden_dims: list[int], init_noise_std: float = 1.0):
        super().__init__()
        self.mlp = _build_mlp(input_dim, action_dim, hidden_dims)
        self.std = nn.Parameter(init_noise_std * torch.ones(action_dim))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.mlp(x)
        std = self.std.expand_as(mean)
        return mean, std


class ActorCritic(nn.Module):
    """Teacher and student actors, privileged encoder, adaptation module and critic.

    Args:
        num_policy_obs: size of the ``policy`` observation group (all history frames).
        num_priv_obs: size of the ``priv`` group.
        num_priv_critic_obs: size of the ``priv_critic`` group.
        num_policy_hist_obs: size of the ``policy_hist`` group, ``T * sum(policy_frame_dims)``.
        action_dim: number of actions.
        policy_frame_dims: per-frame sizes of the terms of the ``policy`` / ``policy_hist``
            groups, in declaration order.
    """

    RAW_OBS_CLIP = 1e5
    NORMALIZED_OBS_CLIP = 100.0

    def __init__(
        self,
        num_policy_obs: int,
        num_priv_obs: int,
        num_priv_critic_obs: int,
        num_policy_hist_obs: int,
        action_dim: int,
        policy_frame_dims: tuple[int, ...],
        actor_hidden_dims: list[int],
        critic_hidden_dims: list[int],
        encoder_hidden_dims: list[int],
        adapt_hidden_dims: list[int],
        latent_dim: int,
        init_noise_std: float = 1.0,
        obs_normalization: bool = True,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.num_policy_obs = num_policy_obs
        self.num_priv_obs = num_priv_obs
        self.num_priv_critic_obs = int(num_priv_critic_obs)
        self.num_policy_hist_obs = num_policy_hist_obs
        self.policy_frame_dims = tuple(int(d) for d in policy_frame_dims)
        self.policy_frame_dim = sum(self.policy_frame_dims)
        if num_policy_hist_obs % self.policy_frame_dim != 0:
            raise ValueError(
                f"policy_hist size {num_policy_hist_obs} is not a multiple of the frame size {self.policy_frame_dim}"
            )
        # number of history frames the adaptation module reads
        self.adapt_seq_len = num_policy_hist_obs // self.policy_frame_dim

        # teacher path: privileged observations -> latent
        self.encoder_priv = _build_mlp(num_priv_obs, latent_dim, encoder_hidden_dims)

        # student path: flattened, per-frame normalized observation history -> latent
        self.adapt_module = _build_mlp(num_policy_hist_obs, latent_dim, adapt_hidden_dims)

        actor_input_dim = num_policy_obs + latent_dim
        self.teacher_actor = Actor(actor_input_dim, action_dim, actor_hidden_dims, init_noise_std)
        self.student_actor = Actor(actor_input_dim, action_dim, actor_hidden_dims, init_noise_std)

        critic_input_dim = num_policy_obs + num_priv_obs + self.num_priv_critic_obs
        self.critic = _build_mlp(critic_input_dim, 1, critic_hidden_dims)

        self.obs_normalization = obs_normalization
        self.policy_obs_normalizer: nn.Module = (
            EmpiricalNormalization(num_policy_obs) if obs_normalization else nn.Identity()
        )
        self.priv_obs_normalizer: nn.Module = (
            EmpiricalNormalization(num_priv_obs) if obs_normalization else nn.Identity()
        )
        self.priv_critic_obs_normalizer: nn.Module = (
            EmpiricalNormalization(self.num_priv_critic_obs) if obs_normalization else nn.Identity()
        )
        # One normalizer for a single frame, shared by all frames of the history.
        self.policy_hist_normalizer: nn.Module = (
            EmpiricalNormalization(self.policy_frame_dim) if obs_normalization else nn.Identity()
        )

        # orthogonal initialization with a small gain for every linear layer
        self.apply(self._ortho_init)

    @staticmethod
    def _ortho_init(m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=0.01)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------

    def _normalize_policy_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return self.policy_obs_normalizer(obs).clamp(-self.NORMALIZED_OBS_CLIP, self.NORMALIZED_OBS_CLIP)

    def _normalize_priv_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return self.priv_obs_normalizer(obs).clamp(-self.NORMALIZED_OBS_CLIP, self.NORMALIZED_OBS_CLIP)

    def _normalize_priv_critic_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return self.priv_critic_obs_normalizer(obs).clamp(-self.NORMALIZED_OBS_CLIP, self.NORMALIZED_OBS_CLIP)

    def update_normalization(
        self,
        policy_obs: torch.Tensor,
        priv_obs: torch.Tensor,
        policy_hist_obs: torch.Tensor,
        priv_critic_obs: torch.Tensor,
    ):
        """Update the running statistics of all observation normalizers."""
        if self.obs_normalization:
            self.policy_obs_normalizer.update(policy_obs.clamp(-self.RAW_OBS_CLIP, self.RAW_OBS_CLIP))
            self.priv_obs_normalizer.update(priv_obs.clamp(-self.RAW_OBS_CLIP, self.RAW_OBS_CLIP))
            self.priv_critic_obs_normalizer.update(priv_critic_obs.clamp(-self.RAW_OBS_CLIP, self.RAW_OBS_CLIP))
            frames = deinterleave_history(policy_hist_obs, self.adapt_seq_len, self.policy_frame_dims)
            b, t, d = frames.shape
            self.policy_hist_normalizer.update(frames.reshape(b * t, d).clamp(-self.RAW_OBS_CLIP, self.RAW_OBS_CLIP))

    # ------------------------------------------------------------------
    # Building blocks
    # ------------------------------------------------------------------

    def _critic_value(
        self, pol_norm: torch.Tensor, priv_norm: torch.Tensor, priv_critic_obs: torch.Tensor
    ) -> torch.Tensor:
        """Critic on normalized policy / privileged observations and the raw ``priv_critic`` group."""
        parts = [pol_norm, priv_norm, self._normalize_priv_critic_obs(priv_critic_obs)]
        return self.critic(torch.cat(parts, dim=-1))

    def _policy_hist_frames(self, policy_hist_obs: torch.Tensor) -> torch.Tensor:
        """Flat term-major history ``[B, T * D]`` -> normalized frames ``[B, T, D]``, newest last."""
        frames = deinterleave_history(policy_hist_obs, self.adapt_seq_len, self.policy_frame_dims)
        b, t, d = frames.shape
        fn = self.policy_hist_normalizer(frames.reshape(b * t, d)).clamp(
            -self.NORMALIZED_OBS_CLIP, self.NORMALIZED_OBS_CLIP
        )
        return fn.reshape(b, t, d)

    def _adapt_latent(self, policy_hist_obs: torch.Tensor) -> torch.Tensor:
        """Latent estimated by the adaptation module from the observation history."""
        frames = self._policy_hist_frames(policy_hist_obs)
        return self.adapt_module(frames.flatten(1))

    def precompute_adapt_latent(
        self,
        policy_hist_obs: torch.Tensor,
        chunk_size: int,
        transform_hist=None,
    ) -> torch.Tensor:
        """Adaptation-module latent of every sample, without gradient, computed in chunks.

        The adaptation module does not change during the teacher's PPO epochs, so the latent
        it predicts (the target of the encoder's regularization loss) is computed once per
        iteration. ``transform_hist`` optionally mirrors each chunk first.
        """
        n = policy_hist_obs.shape[0]
        chunk_size = max(1, int(chunk_size))
        outs = []
        with torch.no_grad():
            for s in range(0, n, chunk_size):
                e = min(s + chunk_size, n)
                hist_c = policy_hist_obs[s:e]
                if transform_hist is not None:
                    hist_c = transform_hist(hist_c)
                outs.append(self._adapt_latent(hist_c))
        return torch.cat(outs, dim=0)

    # ------------------------------------------------------------------
    # Rollout
    # ------------------------------------------------------------------

    def act(
        self,
        policy_obs: torch.Tensor,
        priv_obs: torch.Tensor,
        phase: str,
        policy_hist_obs: torch.Tensor,
        priv_critic_obs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample actions. The teacher acts in the ``train`` phase, the student otherwise.

        Returns ``(actions, log_prob, mean, std, value)``.
        """
        pol = self._normalize_policy_obs(policy_obs)
        priv = self._normalize_priv_obs(priv_obs)

        if phase == "train":
            latent = self.encoder_priv(priv)
            mean, std = self.teacher_actor(torch.cat([pol, latent], dim=-1))
        else:
            latent = self._adapt_latent(policy_hist_obs)
            mean, std = self.student_actor(torch.cat([pol, latent], dim=-1))

        dist = Normal(mean, std)
        actions = dist.sample()
        log_prob = dist.log_prob(actions).sum(dim=-1, keepdim=True)

        value = self._critic_value(pol, priv, priv_critic_obs)

        return actions, log_prob, mean.detach(), std.detach(), value

    # ------------------------------------------------------------------
    # PPO update
    # ------------------------------------------------------------------

    def evaluate_actions_train(
        self,
        policy_obs: torch.Tensor,
        priv_obs: torch.Tensor,
        actions: torch.Tensor,
        precomputed_adapt_latent: torch.Tensor,
        priv_critic_obs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Teacher forward pass for a PPO mini-batch.

        Returns ``(log_prob, entropy, value, mean, std, reg_loss)``. ``reg_loss`` is the
        per-sample squared distance ``[B, latent_dim]`` between the encoder's latent and the
        (detached, precomputed) latent of the adaptation module; its gradient pulls the
        encoder towards what the adaptation module can estimate.
        """
        pol = self._normalize_policy_obs(policy_obs)
        priv = self._normalize_priv_obs(priv_obs)

        priv_feature = self.encoder_priv(priv)
        mean, std = self.teacher_actor(torch.cat([pol, priv_feature], dim=-1))
        dist = Normal(mean, std)
        log_prob = dist.log_prob(actions).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)

        value = self._critic_value(pol, priv, priv_critic_obs)

        reg_loss = F.mse_loss(precomputed_adapt_latent, priv_feature, reduction="none")

        return log_prob, entropy, value, mean, std, reg_loss

    def evaluate_actions_finetune(
        self,
        policy_obs: torch.Tensor,
        priv_obs: torch.Tensor,
        actions: torch.Tensor,
        policy_hist_obs: torch.Tensor,
        priv_critic_obs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Student forward pass for a PPO mini-batch. Returns ``(log_prob, entropy, value, mean, std)``."""
        pol = self._normalize_policy_obs(policy_obs)
        priv = self._normalize_priv_obs(priv_obs)

        priv_pred = self._adapt_latent(policy_hist_obs)
        mean, std = self.student_actor(torch.cat([pol, priv_pred], dim=-1))
        dist = Normal(mean, std)
        log_prob = dist.log_prob(actions).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)

        value = self._critic_value(pol, priv, priv_critic_obs)

        return log_prob, entropy, value, mean, std

    def evaluate(self, policy_obs: torch.Tensor, priv_obs: torch.Tensor, priv_critic_obs: torch.Tensor) -> torch.Tensor:
        """Value estimate only."""
        pol = self._normalize_policy_obs(policy_obs)
        priv = self._normalize_priv_obs(priv_obs)
        return self._critic_value(pol, priv, priv_critic_obs)

    def compute_adapt_loss(self, priv_obs: torch.Tensor, policy_hist_obs: torch.Tensor) -> torch.Tensor:
        """Per-sample squared distance ``[B, latent_dim]`` between the adaptation module's latent
        and the (detached) latent of the privileged encoder."""
        priv = self._normalize_priv_obs(priv_obs)
        with torch.no_grad():
            priv_feature = self.encoder_priv(priv)
        priv_pred = self._adapt_latent(policy_hist_obs)
        return F.mse_loss(priv_pred, priv_feature, reduction="none")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def act_inference(
        self,
        policy_obs: torch.Tensor,
        priv_obs: torch.Tensor | None = None,
        phase: str = "finetune",
        policy_hist_obs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Mean action. With ``phase="train"`` and privileged observations: the teacher; otherwise the student."""
        pol = self._normalize_policy_obs(policy_obs)
        if phase == "train" and priv_obs is not None:
            priv = self._normalize_priv_obs(priv_obs)
            latent = self.encoder_priv(priv)
            mean, _ = self.teacher_actor(torch.cat([pol, latent], dim=-1))
            return mean
        latent = self._adapt_latent(policy_hist_obs)
        mean, _ = self.student_actor(torch.cat([pol, latent], dim=-1))
        return mean

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def hard_copy_teacher_to_student(self):
        """Copy the teacher actor (weights and standard deviation) into the student actor."""
        from torch.nn.parallel import DistributedDataParallel as DDP

        src = self.teacher_actor.module if isinstance(self.teacher_actor, DDP) else self.teacher_actor
        dst = self.student_actor.module if isinstance(self.student_actor, DDP) else self.student_actor
        dst.load_state_dict(src.state_dict())
