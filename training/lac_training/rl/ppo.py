"""PPO algorithm of the three-phase teacher-student training of LAC.

:class:`PPO` holds the optimizers and performs the update of the current phase:

* ``train``: PPO on the teacher actor and the privileged encoder (``encoder_priv``), and on the
  critic. A regularization loss pulls the encoder's latent towards the latent of the adaptation
  module (``adapt_module``), and after the PPO epochs the adaptation module is regressed onto
  the encoder's latent.
* ``adapt``: only the adaptation module is trained, by the same regression.
* ``finetune``: PPO on the student actor and the adaptation module, and on the critic. Nothing
  is updated during the first 2.5 % of the phase.

Optimizers. There are four: teacher (teacher actor + privileged encoder), student (student
actor + adaptation module), critic, and estimator (the adaptation module alone, for the
regression).

Learning rate. Once a warm-up fraction of the phase has passed, the learning rate of the
teacher or student optimizer is adapted to keep the KL divergence between the policy that
collected the data and the updated policy near a target. This trust region concerns the actor
only, so the other optimizers keep their learning rate.

Mirror symmetry. When it is enabled, each mini-batch is evaluated a second time on mirrored
observations. The surrogate, the entropy and the KL divergence use the original half only; the
value loss, the encoder regularization loss and the adaptation loss use both halves. A
consistency loss penalizes the actor when its output on the mirrored half is not the mirror of
its output on the original half.

Reset steps. Samples marked ``is_init`` (the first step after a reset) are left out of the
advantage statistics and of the losses. The consistency loss and the KL divergence are the
exceptions: they use every sample.

Multi-GPU. Every process of a multi-GPU run (a rank) wraps the trainable sub-modules in
DistributedDataParallel, which averages their gradients over the ranks. The advantage
statistics and the KL divergence are computed over all ranks, rank 0 sets the learning rate,
and the observation normalizers are copied from rank 0 to the other ranks every 32 updates.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP

from .actor_critic import ActorCritic


class _Storage:
    """Rollout buffer of ``num_steps`` steps of ``num_envs`` environments.

    The observations are not stored here: the runner keeps them and hands them to
    :meth:`PPO.set_obs_buffers`.
    """

    def __init__(
        self,
        num_envs: int,
        num_steps: int,
        action_dim: int,
        device: torch.device,
    ):
        self.device = device
        self.num_envs = num_envs
        self.num_steps = num_steps
        self.action_dim = action_dim

        self.actions = torch.zeros(num_steps, num_envs, action_dim, device=device)
        self.rewards = torch.zeros(num_steps, num_envs, 1, device=device)
        self.dones = torch.zeros(num_steps, num_envs, 1, device=device)
        self.values = torch.zeros(num_steps, num_envs, 1, device=device)
        self.log_probs = torch.zeros(num_steps, num_envs, 1, device=device)
        self.mu = torch.zeros(num_steps, num_envs, action_dim, device=device)
        self.sigma = torch.zeros(num_steps, num_envs, action_dim, device=device)
        self.returns = torch.zeros(num_steps, num_envs, 1, device=device)
        self.advantages = torch.zeros(num_steps, num_envs, 1, device=device)
        self.is_init = torch.zeros(num_steps, num_envs, 1, device=device)

        self.step = 0

    def add(self, actions, rewards, dones, values, log_probs, mu, sigma, is_init):
        self.actions[self.step].copy_(actions)
        self.rewards[self.step].copy_(rewards.view(-1, 1))
        self.dones[self.step].copy_(dones.view(-1, 1))
        self.values[self.step].copy_(values.view(-1, 1))
        self.log_probs[self.step].copy_(log_probs.view(-1, 1))
        self.mu[self.step].copy_(mu)
        self.sigma[self.step].copy_(sigma)
        self.is_init[self.step].copy_(is_init.view(-1, 1).float())
        self.step += 1

    def clear(self):
        self.step = 0

    def compute_returns(self, last_values: torch.Tensor, gamma: float, lam: float):
        """Returns and unnormalized advantages by generalized advantage estimation (GAE).

        :class:`PPO` normalizes the advantages afterwards, with statistics over all ranks.
        """
        advantage = torch.zeros(self.num_envs, 1, device=self.device)
        for step in reversed(range(self.num_steps)):
            next_values = last_values if step == self.num_steps - 1 else self.values[step + 1]
            next_not_done = 1.0 - self.dones[step].float()
            delta = self.rewards[step] + next_not_done * gamma * next_values - self.values[step]
            advantage = delta + next_not_done * gamma * lam * advantage
            self.returns[step] = advantage + self.values[step]
        self.advantages = self.returns - self.values


class PPO:
    """PPO of the three-phase teacher-student training; see the module docstring.

    Arguments that are not listed are the usual PPO hyper-parameters.

    Args:
        actor_critic: the networks.
        phase: ``train``, ``adapt`` or ``finetune``.
        estimator_num_mini_batches: mini-batches of the adaptation-module regression;
            ``num_mini_batches`` if not given. A larger value lowers the memory use of the
            regression without adding PPO gradient steps.
        entropy_coef_start, entropy_coef_end: entropy coefficient at the start and at the end of
            the phase.
        learning_rate: learning rate of the optimizers. The teacher and student optimizers start
            from it; the critic and estimator optimizers keep it.
        desired_kl: target KL divergence of the adaptive learning rate; ``None`` turns it off.
        reg_lambda: final weight of the encoder regularization loss.
        reg_ramp_ratio: fraction of the phase over which this weight rises linearly from 0.
        estimator_epochs: epochs of the adaptation-module regression per update.
        adaptive_lr_warmup_progress: fraction of the phase before the learning rate starts to
            adapt. Keep it small: KL spikes tend to come early in the train phase, and the
            adaptive learning rate can only damp them once it is active.
        symmetry_loss_loc_weight, symmetry_loss_std_weight: weights of the actor consistency loss
            on the mean and on the standard deviation of the action.
        multi_gpu_cfg: ``world_size``, ``global_rank`` and ``local_rank`` of this process; ``None``
            for a single process.
    """

    def __init__(
        self,
        actor_critic: ActorCritic,
        *,
        phase: str = "train",
        num_learning_epochs: int = 5,
        num_mini_batches: int = 8,
        estimator_num_mini_batches: int | None = None,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef_start: float = 0.005,
        entropy_coef_end: float = 0.002,
        learning_rate: float = 5e-4,
        max_grad_norm: float = 1.0,
        use_clipped_value_loss: bool = True,
        desired_kl: float | None = 0.01,
        reg_lambda: float = 0.2,
        reg_ramp_ratio: float = 1.0,
        estimator_epochs: int = 2,
        adaptive_lr_warmup_progress: float = 0.02,
        symmetry_loss_loc_weight: float = 0.2,
        symmetry_loss_std_weight: float = 10.0,
        device: str | torch.device = "cpu",
        multi_gpu_cfg: dict | None = None,
    ):
        self.device = device
        self.actor_critic = actor_critic.to(device)
        self.phase = phase

        self.gamma = gamma
        self.lam = lam
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.estimator_num_mini_batches = estimator_num_mini_batches or num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef_start = entropy_coef_start
        self.entropy_coef_end = entropy_coef_end
        self.entropy_coef = entropy_coef_start
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.desired_kl = desired_kl
        self.reg_lambda_max = reg_lambda
        self.reg_lambda = 0.0
        self.reg_ramp_ratio = reg_ramp_ratio
        self.estimator_epochs = estimator_epochs
        self.learning_rate = learning_rate
        self.progress = 0.0
        self.adaptive_lr_warmup_progress = adaptive_lr_warmup_progress

        # Mirror symmetry is off until the runner supplies the transforms (set_symmetry_transforms).
        self._sym_loc_weight = symmetry_loss_loc_weight
        self._sym_std_weight = symmetry_loss_std_weight
        self._symmetry_enabled = False
        self._sym_policy: object = None
        self._sym_priv: object = None
        self._sym_action: object = None
        self._sym_policy_hist: object = None
        self._sym_priv_critic: object = None
        # Observation buffers of the rollout, handed over by the runner (set_obs_buffers).
        self._priv_critic_obs_buffer: torch.Tensor | None = None
        self._policy_hist_buffer: torch.Tensor | None = None

        # Teacher optimizer: teacher actor (including its action std) and privileged encoder.
        self.opt_teacher = optim.Adam(
            [
                {"params": actor_critic.teacher_actor.parameters()},
                {"params": actor_critic.encoder_priv.parameters()},
            ],
            lr=learning_rate,
        )

        # Student optimizer: student actor (including its action std) and adaptation module.
        self.opt_student = optim.Adam(
            [
                {"params": actor_critic.student_actor.parameters()},
                {"params": actor_critic.adapt_module.parameters()},
            ],
            lr=learning_rate,
        )

        self.opt_critic = optim.Adam(actor_critic.critic.parameters(), lr=learning_rate)

        # Estimator optimizer: the adaptation module alone, for its regression onto the encoder's
        # latent in the train and adapt phases.
        self.opt_estimator = optim.Adam(actor_critic.adapt_module.parameters(), lr=learning_rate)

        # parameter lists for gradient clipping
        self._teacher_params = (
            list(actor_critic.teacher_actor.parameters())
            + list(actor_critic.encoder_priv.parameters())
        )
        self._student_params = (
            list(actor_critic.student_actor.parameters())
            + list(actor_critic.adapt_module.parameters())
        )
        self._critic_params = list(actor_critic.critic.parameters())
        self._adapt_params = list(actor_critic.adapt_module.parameters())

        # Multi-GPU: this process is rank ``global_rank`` of ``world_size``.
        self.world_size = 1
        self.global_rank = 0
        self._num_updates = 0
        if multi_gpu_cfg is not None:
            self.world_size = multi_gpu_cfg["world_size"]
            self.global_rank = multi_gpu_cfg["global_rank"]
            self._wrap_ddp(multi_gpu_cfg["local_rank"])

        self.storage: _Storage | None = None

    # ------------------------------------------------------------------ #
    # Multi-GPU and mirror symmetry
    # ------------------------------------------------------------------ #

    def _wrap_ddp(self, local_rank: int):
        """Wrap every trainable sub-module in its own DistributedDataParallel.

        The environment variable ``LAC_GPU_OFFSET`` shifts the GPU index of all ranks. The runner
        selects its device the same way, so that the modules and the data are on the same GPU.
        """
        import os
        dev = local_rank + int(os.environ.get("LAC_GPU_OFFSET", "0"))
        ddp_kwargs = dict(
            device_ids=[dev], output_device=dev,
            broadcast_buffers=True, find_unused_parameters=True,
        )
        ac = self.actor_critic
        ac.teacher_actor = DDP(ac.teacher_actor, **ddp_kwargs)
        ac.student_actor = DDP(ac.student_actor, **ddp_kwargs)
        ac.encoder_priv = DDP(ac.encoder_priv, **ddp_kwargs)
        ac.critic = DDP(ac.critic, **ddp_kwargs)
        ac.adapt_module = DDP(ac.adapt_module, **ddp_kwargs)

    def set_symmetry_transforms(
        self,
        policy_transform,
        priv_transform,
        action_transform,
        policy_hist_transform,
        priv_critic_transform,
    ) -> None:
        """Turn on the mirror symmetry and store the transforms, which the runner builds.

        From then on every mini-batch is evaluated a second time, on mirrored observations:

        * surrogate, entropy and KL divergence use the original half only, the samples the policy
          actually collected;
        * value loss, encoder regularization loss and adaptation loss use both halves, which
          doubles their data;
        * a consistency loss penalizes the actor when its output on the mirrored half is not the
          mirror of its output on the original half.

        Args:
            policy_transform: mirror of the ``policy`` observation group.
            priv_transform: mirror of the ``priv`` group.
            action_transform: mirror of the action vector. It mirrors the stored actions for the
                mirrored half and maps the actor's output on that half back for the consistency
                loss.
            policy_hist_transform: mirror of the ``policy_hist`` group.
            priv_critic_transform: mirror of the ``priv_critic`` group.
        """
        self._sym_policy = policy_transform
        self._sym_priv = priv_transform
        self._sym_action = action_transform
        self._sym_policy_hist = policy_hist_transform
        self._sym_priv_critic = priv_critic_transform
        self._symmetry_enabled = True

    def broadcast_parameters(self):
        """Copy the observation normalizers of rank 0 to all ranks, every 32 updates.

        The normalizers are not wrapped in DistributedDataParallel. Each rank updates them with the
        observations of its own environments, so their statistics would otherwise drift apart.
        """
        if self.world_size <= 1:
            return
        self._num_updates += 1
        if self._num_updates % 32 != 0:
            return
        for m in (self.actor_critic.policy_obs_normalizer, self.actor_critic.priv_obs_normalizer,
                  self.actor_critic.policy_hist_normalizer,
                  self.actor_critic.priv_critic_obs_normalizer):
            for buf in m.buffers():
                dist.broadcast(buf, src=0)

    # ------------------------------------------------------------------ #
    # Storage
    # ------------------------------------------------------------------ #

    def init_storage(self, num_envs: int, num_steps: int):
        self.storage = _Storage(num_envs, num_steps, self.actor_critic.action_dim, self.device)

    # ------------------------------------------------------------------ #
    # Rollout helpers
    # ------------------------------------------------------------------ #

    def act(
        self,
        policy_obs: torch.Tensor,
        priv_obs: torch.Tensor,
        policy_hist_obs: torch.Tensor,
        priv_critic_obs: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """Sample actions for one rollout step: from the teacher in the ``train`` phase, from the
        student otherwise. Also returns what :meth:`process_env_step` stores."""
        result = self.actor_critic.act(
            policy_obs, priv_obs, self.phase, policy_hist_obs, priv_critic_obs,
        )
        actions, log_prob, mean, std, value = result
        info = {
            "actions": actions.detach(),
            "log_prob": log_prob.detach(),
            "mean": mean,
            "std": std,
            "value": value.detach(),
        }
        return actions.detach(), info

    def process_env_step(
        self,
        info: dict,
        reward: torch.Tensor,
        dones: torch.Tensor,
        infos: dict,
        is_init: torch.Tensor,
    ):
        """Store one step. ``is_init`` is set for the environments whose episode starts with it."""
        reward = reward.clone()
        # A timed-out episode is truncated, not terminated: bootstrap with the discounted value.
        if "time_outs" in infos:
            reward += self.gamma * info["value"].squeeze(-1) * infos["time_outs"].to(self.device)
        self.storage.add(
            actions=info["actions"],
            rewards=reward,
            dones=dones,
            values=info["value"],
            log_probs=info["log_prob"],
            mu=info["mean"],
            sigma=info["std"],
            is_init=is_init,
        )

    def compute_returns(
        self,
        policy_obs: torch.Tensor,
        priv_obs: torch.Tensor,
        priv_critic_obs: torch.Tensor,
    ):
        """Compute the returns and the normalized advantages of the rollout. The observations are
        those after its last step; their value bootstraps the returns."""
        last_values = self.actor_critic.evaluate(policy_obs, priv_obs, priv_critic_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)
        self._normalize_advantages_global()

    def _normalize_advantages_global(self):
        """Normalize the advantages to zero mean and unit standard deviation.

        The statistics leave out the ``is_init`` samples and are taken over all ranks, so that
        every rank normalizes with the same constants.
        """
        valid = (self.storage.is_init.squeeze(-1) < 0.5).float()  # [num_steps, num_envs]
        adv = self.storage.advantages.squeeze(-1)

        # sum and number of the valid samples; all_reduce turns them into totals over all ranks
        local_sum = (adv * valid).sum()
        local_count = valid.sum()

        if self.world_size > 1:
            dist.all_reduce(local_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_count, op=dist.ReduceOp.SUM)

        count = local_count.clamp(min=1.0)
        mean_a = local_sum / count

        # sum of the squared deviations from the global mean
        local_sq_sum = ((adv - mean_a).pow(2) * valid).sum()
        if self.world_size > 1:
            dist.all_reduce(local_sq_sum, op=dist.ReduceOp.SUM)
        var_a = local_sq_sum / count
        std_a = var_a.clamp(min=0.0).sqrt() + 1e-8

        self.storage.advantages = ((adv - mean_a) / std_a).unsqueeze(-1)

    # ------------------------------------------------------------------ #
    # Schedule
    # ------------------------------------------------------------------ #

    def step_schedule(self, progress: float):
        """Update the schedules. ``progress`` is the fraction of the phase that has passed.

        The weight of the encoder regularization loss rises linearly from 0 to ``reg_lambda`` over
        the first ``reg_ramp_ratio`` of the phase. The entropy coefficient is annealed
        exponentially from its start value to its end value.
        """
        self.progress = progress
        self.reg_lambda = min(progress / self.reg_ramp_ratio, 1.0) * self.reg_lambda_max
        start = self.entropy_coef_start
        end = self.entropy_coef_end
        self.entropy_coef = start * (end / start) ** progress

    # ------------------------------------------------------------------ #
    # Observation buffers (set by the runner)
    # ------------------------------------------------------------------ #

    def set_obs_buffers(
        self,
        obs_buffer: torch.Tensor,
        priv_obs_buffer: torch.Tensor,
        policy_hist_buffer: torch.Tensor,
        priv_critic_obs_buffer: torch.Tensor,
    ):
        """Hand over the observations of the rollout: one tensor ``[num_steps, num_envs, size]`` for
        each of the observation groups ``policy``, ``priv``, ``policy_hist`` and ``priv_critic``."""
        self._obs_buffer = obs_buffer
        self._priv_obs_buffer = priv_obs_buffer
        self._policy_hist_buffer = policy_hist_buffer
        self._priv_critic_obs_buffer = priv_critic_obs_buffer

    # ------------------------------------------------------------------ #
    # PPO update
    # ------------------------------------------------------------------ #

    def update(self) -> dict[str, float]:
        """Run the update of the current phase on the collected rollout. Returns the mean losses."""
        if self.phase == "train":
            return self._update_train()
        if self.phase == "adapt":
            return self._update_adapt()
        # finetune: nothing is updated during the first 2.5 % of the phase; the rollout is discarded
        if self.progress < 0.025:
            self.storage.clear()
            return {"surrogate": 0.0, "value": 0.0, "entropy": 0.0, "kl": 0.0, "warmup": 1.0}
        return self._update_finetune()

    def _update_train(self) -> dict[str, float]:
        """Train phase: PPO on the teacher actor, the privileged encoder and the critic; then the
        regression of the adaptation module onto the encoder's latent."""
        obs_flat = self._obs_buffer.flatten(0, 1)
        priv_flat = self._priv_obs_buffer.flatten(0, 1)
        hist_flat = self._policy_hist_buffer.flatten(0, 1)
        priv_critic_flat = self._priv_critic_obs_buffer.flatten(0, 1)
        batch_size = self.storage.num_envs * self.storage.num_steps
        mini_batch_size = batch_size // self.num_mini_batches

        loss_sums: dict[str, float] = {
            "surrogate": 0.0, "value": 0.0, "entropy": 0.0, "kl": 0.0, "reg": 0.0,
            "sym_loc": 0.0, "sym_std": 0.0,
        }
        n_updates = 0

        actions_flat = self.storage.actions.flatten(0, 1)
        values_flat = self.storage.values.flatten(0, 1)
        returns_flat = self.storage.returns.flatten(0, 1)
        old_lp_flat = self.storage.log_probs.flatten(0, 1)
        adv_flat = self.storage.advantages.flatten(0, 1)
        old_mu_flat = self.storage.mu.flatten(0, 1)
        old_sigma_flat = self.storage.sigma.flatten(0, 1)
        is_init_flat = self.storage.is_init.flatten(0, 1)  # [B, 1]

        # The adaptation module does not change during the PPO epochs below, so its latent (the
        # detached target of the encoder regularization loss) is the same in every epoch and
        # mini-batch. Compute it once, without gradient and in chunks. The history is mirrored chunk
        # by chunk as well, so that its mirrored copy never has to be held in memory as a whole.
        adapt_lat_all = self.actor_critic.precompute_adapt_latent(hist_flat, mini_batch_size)
        adapt_lat_sym_all = None
        if self._symmetry_enabled:
            adapt_lat_sym_all = self.actor_critic.precompute_adapt_latent(
                hist_flat, mini_batch_size, transform_hist=self._sym_policy_hist,
            )

        for _epoch in range(self.num_learning_epochs):
            indices = torch.randperm(batch_size, device=self.device)
            epoch_kls: list[float] = []
            for i in range(self.num_mini_batches):
                idx = indices[i * mini_batch_size : (i + 1) * mini_batch_size]

                pol_batch = obs_flat[idx]
                priv_batch = priv_flat[idx]
                priv_critic_batch = priv_critic_flat[idx]
                act_batch = actions_flat[idx]
                old_lp = old_lp_flat[idx]
                adv = adv_flat[idx]
                ret = returns_flat[idx]
                tgt_val = values_flat[idx]
                old_mu = old_mu_flat[idx]
                old_sig = old_sigma_flat[idx]
                valid = (is_init_flat[idx].squeeze(-1) < 0.5)  # [B], False for is_init samples

                log_prob, entropy, value, mu, sigma, reg_loss = (
                    self.actor_critic.evaluate_actions_train(
                        pol_batch, priv_batch, act_batch,
                        precomputed_adapt_latent=adapt_lat_all[idx],
                        priv_critic_obs=priv_critic_batch,
                    )
                )

                # Mirrored half: the same samples with mirrored observations and actions.
                if self._symmetry_enabled:
                    pol_sym = self._sym_policy(pol_batch)
                    priv_sym = self._sym_priv(priv_batch)
                    act_sym = self._sym_action(act_batch)
                    priv_critic_sym = self._sym_priv_critic(priv_critic_batch)
                    log_prob_s, entropy_s, value_s, mu_s, sigma_s, reg_loss_s = (
                        self.actor_critic.evaluate_actions_train(
                            pol_sym, priv_sym, act_sym,
                            precomputed_adapt_latent=adapt_lat_sym_all[idx],
                            priv_critic_obs=priv_critic_sym,
                        )
                    )

                # KL divergence on the original half only: the trust region is measured on the
                # samples the policy collected.
                kl_mean = self._compute_kl(mu, sigma, old_mu, old_sig)
                epoch_kls.append(kl_mean)

                # surrogate loss, original half only
                ratio = torch.exp(log_prob - old_lp)
                surr1 = -adv.squeeze(-1) * ratio.squeeze(-1)
                surr2 = -adv.squeeze(-1) * ratio.squeeze(-1).clamp(1 - self.clip_param, 1 + self.clip_param)
                surrogate_loss = self.masked_mean(torch.max(surr1, surr2), valid)

                # entropy, original half only
                entropy_mean = self.masked_mean(entropy.squeeze(-1), valid)

                # Value loss on both halves: a mirrored sample has the same return as the original.
                if self._symmetry_enabled:
                    value_full = torch.cat([value, value_s], dim=0)
                    ret_full = torch.cat([ret, ret], dim=0)
                    tgt_val_full = torch.cat([tgt_val, tgt_val], dim=0)
                    valid_full = torch.cat([valid, valid], dim=0)
                    value_loss = self._value_loss(value_full, ret_full, tgt_val_full, valid=valid_full)
                else:
                    value_loss = self._value_loss(value, ret, tgt_val, valid=valid)

                # encoder regularization loss on both halves
                if self._symmetry_enabled:
                    reg_loss_full = torch.cat([reg_loss, reg_loss_s], dim=0)
                    valid_full = torch.cat([valid, valid], dim=0)
                    reg_loss_val = self.masked_mean(reg_loss_full, valid_full)
                else:
                    reg_loss_val = self.masked_mean(reg_loss, valid)

                # Consistency loss of the actor: its mean and standard deviation on the mirrored
                # half, mirrored back, should equal those on the original half. The standard
                # deviation is a magnitude, so it is only permuted, without the sign changes.
                if self._symmetry_enabled:
                    sym_loss_loc = (
                        nn.functional.mse_loss(mu, self._sym_action(mu_s))
                        * self._sym_loc_weight
                    )
                    sym_loss_std = (
                        nn.functional.mse_loss(
                            sigma, self._sym_action(sigma_s, sign=False),
                        )
                        * self._sym_std_weight
                    )
                else:
                    sym_loss_loc = torch.zeros((), device=self.device)
                    sym_loss_std = torch.zeros((), device=self.device)

                total_loss = (
                    surrogate_loss
                    - self.entropy_coef * entropy_mean
                    + self.value_loss_coef * value_loss
                    + self.reg_lambda * reg_loss_val
                    + sym_loss_loc
                    + sym_loss_std
                )

                self.opt_teacher.zero_grad()
                self.opt_critic.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(self._teacher_params, self.max_grad_norm)
                nn.utils.clip_grad_norm_(self._critic_params, self.max_grad_norm)
                self.opt_teacher.step()
                self.opt_critic.step()

                loss_sums["surrogate"] += surrogate_loss.item()
                loss_sums["value"] += value_loss.item()
                loss_sums["entropy"] += entropy_mean.item()
                loss_sums["kl"] += kl_mean
                loss_sums["reg"] += reg_loss_val.item()
                loss_sums["sym_loc"] += sym_loss_loc.item()
                loss_sums["sym_std"] += sym_loss_std.item()
                n_updates += 1

            # Once per epoch, adapt the learning rate of the teacher optimizer to the mean KL
            # divergence. The critic optimizer keeps its learning rate.
            if epoch_kls:
                self._adjust_lr(
                    sum(epoch_kls) / len(epoch_kls),
                    self.opt_teacher,
                )

        # Regression of the adaptation module onto the encoder's latent, on both halves.
        adapt_loss_sum = 0.0
        adapt_n = 0
        est_nmb = self.estimator_num_mini_batches
        est_mbs = batch_size // est_nmb
        for _epoch in range(self.estimator_epochs):
            indices = torch.randperm(batch_size, device=self.device)
            for i in range(est_nmb):
                idx = indices[i * est_mbs : (i + 1) * est_mbs]
                valid = (is_init_flat[idx].squeeze(-1) < 0.5)
                priv_mb = priv_flat[idx]
                hist_mb = hist_flat[idx]
                al_orig = self.actor_critic.compute_adapt_loss(priv_mb, hist_mb)
                if self._symmetry_enabled:
                    priv_sym = self._sym_priv(priv_mb)
                    hist_sym = self._sym_policy_hist(hist_mb)
                    al_sym = self.actor_critic.compute_adapt_loss(priv_sym, hist_sym)
                    al_per_sample = torch.cat([al_orig, al_sym], dim=0)
                    valid_full = torch.cat([valid, valid], dim=0)
                    al = self.masked_mean(al_per_sample, valid_full)
                else:
                    al = self.masked_mean(al_orig, valid)
                self.opt_estimator.zero_grad()
                al.backward()
                nn.utils.clip_grad_norm_(self._adapt_params, self.max_grad_norm)
                self.opt_estimator.step()
                adapt_loss_sum += al.item()
                adapt_n += 1

        n = max(n_updates, 1)
        result = {k: v / n for k, v in loss_sums.items()}
        result["adapt"] = adapt_loss_sum / max(adapt_n, 1)
        self.broadcast_parameters()
        self.storage.clear()
        return result

    def _update_adapt(self) -> dict[str, float]:
        """Adapt phase: regression of the adaptation module onto the latent of the privileged
        encoder, which is not trained. With the mirror symmetry on, the regression uses both
        halves."""
        priv_flat = self._priv_obs_buffer.flatten(0, 1)
        hist_flat = self._policy_hist_buffer.flatten(0, 1)
        is_init_flat = self.storage.is_init.flatten(0, 1)
        batch_size = self.storage.num_envs * self.storage.num_steps

        adapt_loss_sum = 0.0
        adapt_n = 0
        est_nmb = self.estimator_num_mini_batches
        est_mbs = batch_size // est_nmb
        for _epoch in range(self.estimator_epochs):
            indices = torch.randperm(batch_size, device=self.device)
            for i in range(est_nmb):
                idx = indices[i * est_mbs : (i + 1) * est_mbs]
                valid = (is_init_flat[idx].squeeze(-1) < 0.5)
                priv_mb = priv_flat[idx]
                hist_mb = hist_flat[idx]
                al_orig = self.actor_critic.compute_adapt_loss(priv_mb, hist_mb)
                if self._symmetry_enabled:
                    priv_sym = self._sym_priv(priv_mb)
                    hist_sym = self._sym_policy_hist(hist_mb)
                    al_sym = self.actor_critic.compute_adapt_loss(priv_sym, hist_sym)
                    al_per_sample = torch.cat([al_orig, al_sym], dim=0)
                    valid_full = torch.cat([valid, valid], dim=0)
                    al = self.masked_mean(al_per_sample, valid_full)
                else:
                    al = self.masked_mean(al_orig, valid)
                self.opt_estimator.zero_grad()
                al.backward()
                nn.utils.clip_grad_norm_(self._adapt_params, self.max_grad_norm)
                self.opt_estimator.step()
                adapt_loss_sum += al.item()
                adapt_n += 1

        result = {"adapt": adapt_loss_sum / max(adapt_n, 1)}
        self.broadcast_parameters()
        self.storage.clear()
        return result

    def _update_finetune(self) -> dict[str, float]:
        """Finetune phase: PPO on the student actor, the adaptation module and the critic."""
        obs_flat = self._obs_buffer.flatten(0, 1)
        priv_flat = self._priv_obs_buffer.flatten(0, 1)
        hist_flat = self._policy_hist_buffer.flatten(0, 1)
        priv_critic_flat = self._priv_critic_obs_buffer.flatten(0, 1)
        batch_size = self.storage.num_envs * self.storage.num_steps
        mini_batch_size = batch_size // self.num_mini_batches

        loss_sums: dict[str, float] = {
            "surrogate": 0.0, "value": 0.0, "entropy": 0.0, "kl": 0.0,
            "sym_loc": 0.0, "sym_std": 0.0,
        }
        n_updates = 0

        actions_flat = self.storage.actions.flatten(0, 1)
        values_flat = self.storage.values.flatten(0, 1)
        returns_flat = self.storage.returns.flatten(0, 1)
        old_lp_flat = self.storage.log_probs.flatten(0, 1)
        adv_flat = self.storage.advantages.flatten(0, 1)
        old_mu_flat = self.storage.mu.flatten(0, 1)
        old_sigma_flat = self.storage.sigma.flatten(0, 1)
        is_init_flat = self.storage.is_init.flatten(0, 1)

        for _epoch in range(self.num_learning_epochs):
            indices = torch.randperm(batch_size, device=self.device)
            epoch_kls: list[float] = []
            for i in range(self.num_mini_batches):
                idx = indices[i * mini_batch_size : (i + 1) * mini_batch_size]

                pol_batch = obs_flat[idx]
                priv_batch = priv_flat[idx]
                hist_batch = hist_flat[idx]
                priv_critic_batch = priv_critic_flat[idx]
                act_batch = actions_flat[idx]
                old_lp = old_lp_flat[idx]
                adv = adv_flat[idx]
                ret = returns_flat[idx]
                tgt_val = values_flat[idx]
                old_mu = old_mu_flat[idx]
                old_sig = old_sigma_flat[idx]
                valid = (is_init_flat[idx].squeeze(-1) < 0.5)

                log_prob, entropy, value, mu, sigma = (
                    self.actor_critic.evaluate_actions_finetune(
                        pol_batch, priv_batch, act_batch, hist_batch,
                        priv_critic_obs=priv_critic_batch,
                    )
                )

                # Mirrored half, as in the train phase; here the history is mirrored too.
                if self._symmetry_enabled:
                    pol_sym = self._sym_policy(pol_batch)
                    priv_sym = self._sym_priv(priv_batch)
                    act_sym = self._sym_action(act_batch)
                    hist_sym = self._sym_policy_hist(hist_batch)
                    priv_critic_sym = self._sym_priv_critic(priv_critic_batch)
                    _, _, value_s, mu_s, sigma_s = (
                        self.actor_critic.evaluate_actions_finetune(
                            pol_sym, priv_sym, act_sym, hist_sym,
                            priv_critic_obs=priv_critic_sym,
                        )
                    )

                # KL divergence, original half only
                kl_mean = self._compute_kl(mu, sigma, old_mu, old_sig)
                epoch_kls.append(kl_mean)

                # surrogate loss, original half only
                ratio = torch.exp(log_prob - old_lp)
                surr1 = -adv.squeeze(-1) * ratio.squeeze(-1)
                surr2 = -adv.squeeze(-1) * ratio.squeeze(-1).clamp(1 - self.clip_param, 1 + self.clip_param)
                surrogate_loss = self.masked_mean(torch.max(surr1, surr2), valid)

                # entropy, original half only
                entropy_mean = self.masked_mean(entropy.squeeze(-1), valid)

                # value loss on both halves
                if self._symmetry_enabled:
                    value_full = torch.cat([value, value_s], dim=0)
                    ret_full = torch.cat([ret, ret], dim=0)
                    tgt_val_full = torch.cat([tgt_val, tgt_val], dim=0)
                    valid_full = torch.cat([valid, valid], dim=0)
                    value_loss = self._value_loss(value_full, ret_full, tgt_val_full, valid=valid_full)
                else:
                    value_loss = self._value_loss(value, ret, tgt_val, valid=valid)

                # consistency loss of the actor, as in the train phase
                if self._symmetry_enabled:
                    sym_loss_loc = (
                        nn.functional.mse_loss(mu, self._sym_action(mu_s))
                        * self._sym_loc_weight
                    )
                    sym_loss_std = (
                        nn.functional.mse_loss(
                            sigma, self._sym_action(sigma_s, sign=False),
                        )
                        * self._sym_std_weight
                    )
                else:
                    sym_loss_loc = torch.zeros((), device=self.device)
                    sym_loss_std = torch.zeros((), device=self.device)

                total_loss = (
                    surrogate_loss
                    - self.entropy_coef * entropy_mean
                    + self.value_loss_coef * value_loss
                    + sym_loss_loc
                    + sym_loss_std
                )

                self.opt_student.zero_grad()
                self.opt_critic.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(self._student_params, self.max_grad_norm)
                nn.utils.clip_grad_norm_(self._critic_params, self.max_grad_norm)
                self.opt_student.step()
                self.opt_critic.step()

                loss_sums["surrogate"] += surrogate_loss.item()
                loss_sums["value"] += value_loss.item()
                loss_sums["entropy"] += entropy_mean.item()
                loss_sums["kl"] += kl_mean
                loss_sums["sym_loc"] += sym_loss_loc.item()
                loss_sums["sym_std"] += sym_loss_std.item()
                n_updates += 1

            # Once per epoch, adapt the learning rate of the student optimizer to the mean KL
            # divergence. The critic optimizer keeps its learning rate.
            if epoch_kls:
                self._adjust_lr(
                    sum(epoch_kls) / len(epoch_kls),
                    self.opt_student,
                )

        n = max(n_updates, 1)
        result = {k: v / n for k, v in loss_sums.items()}
        self.broadcast_parameters()
        self.storage.clear()
        return result

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _value_loss(
        self,
        value: torch.Tensor,
        returns: torch.Tensor,
        target_values: torch.Tensor,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Squared error of the value against the returns, averaged over the ``valid`` samples.

        With ``use_clipped_value_loss``, the loss is the larger of two errors, as in PPO: that of
        the value, and that of the value clipped to within ``clip_param`` of the value of the
        rollout (``target_values``).
        """
        if self.use_clipped_value_loss:
            v_clipped = target_values + (value - target_values).clamp(
                -self.clip_param, self.clip_param,
            )
            vl1 = (value - returns).pow(2)
            vl2 = (v_clipped - returns).pow(2)
            per_sample = torch.max(vl1, vl2)
        else:
            per_sample = (returns - value).pow(2)
        if valid is None:
            return per_sample.mean()
        return self.masked_mean(per_sample.squeeze(-1), valid)

    @staticmethod
    def masked_mean(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Mean of ``x`` over the samples where ``valid`` is set.

        ``valid`` is a mask ``[B]``. ``x`` is ``[B]``, or ``[B, D]`` and then averaged over ``D``
        first.
        """
        valid_f = valid.float()
        n_valid = valid_f.sum().clamp(min=1)
        if x.dim() == 1:
            return (x * valid_f).sum() / n_valid
        x_per_sample = x.mean(dim=-1)
        return (x_per_sample * valid_f).sum() / n_valid

    def _compute_kl(
        self,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        old_mu: torch.Tensor,
        old_sigma: torch.Tensor,
    ) -> float:
        """Mean KL divergence between the policy of the rollout (``old_mu``, ``old_sigma``) and the
        current policy, averaged over all ranks. Returns 0 when ``desired_kl`` is ``None``."""
        if self.desired_kl is None:
            return 0.0

        with torch.inference_mode():
            kl = torch.sum(
                torch.log(sigma / old_sigma + 1e-5)
                + (old_sigma.pow(2) + (old_mu - mu).pow(2)) / (2.0 * sigma.pow(2) + 1e-5)
                - 0.5,
                dim=-1,
            )
            kl_mean = kl.mean()

            # average over the ranks
            if self.world_size > 1:
                dist.all_reduce(kl_mean, op=dist.ReduceOp.SUM)
                kl_mean = kl_mean / self.world_size

            return kl_mean.item()

    def _adjust_lr(
        self,
        kl_mean: float,
        actor_opt: optim.Optimizer,
    ):
        """Adapt the learning rate of ``actor_opt``, the teacher or student optimizer, to the mean
        KL divergence of an epoch.

        Only the actor optimizer is changed. The KL trust region constrains the policy; the critic
        is a regression onto the returns and has no such bound. Lowering its learning rate along
        with the actor's would slow down the value fit and make the advantages noisier.

        The learning rate is divided by 1.1 when the KL divergence is above twice ``desired_kl``
        and multiplied by 1.1 when it is below half of it, within [1e-5, 5e-3]. It stays fixed
        during the warm-up fraction of the phase.
        """
        if self.desired_kl is None or self.progress < self.adaptive_lr_warmup_progress:
            return

        # Rank 0 decides. The broadcast is a collective operation: every rank has to call it,
        # otherwise the ranks that did call it block, waiting for the others.
        if self.global_rank == 0:
            new_lr = self.learning_rate
            if kl_mean > self.desired_kl * 2.0:
                new_lr = max(1e-5, new_lr / 1.1)
            elif kl_mean < self.desired_kl / 2.0:
                new_lr = min(5e-3, new_lr * 1.1)
            self.learning_rate = new_lr

        if self.world_size > 1:
            lr_tensor = torch.tensor(self.learning_rate, device=self.device)
            dist.broadcast(lr_tensor, src=0)
            self.learning_rate = lr_tensor.item()

        for pg in actor_opt.param_groups:
            pg["lr"] = self.learning_rate
