"""Training loop of the three-phase teacher-student PPO.

Each process runs exactly one phase; ``scripts/run_pipeline.sh`` chains them:

* ``train``: PPO on the teacher (actor + privileged encoder) and the critic; the adaptation
  module is regressed onto the encoder's latent on the side.
* ``adapt``: only the adaptation module is trained, on rollouts of the student actor (a copy
  of the teacher actor that reads the adaptation module's latent).
* ``finetune`` (optional): PPO on the student actor and the adaptation module.

Checkpoints
-----------
Loading a checkpoint of an earlier phase transfers the weights only (and copies the teacher
actor into the student when it is a ``train`` checkpoint); the new phase starts at iteration 0.
Loading a checkpoint of the same phase resumes it: iteration counter, optimizers, learning
rate and schedule progress are restored, and only the remaining iterations run.
"""

from __future__ import annotations

import os
import statistics
import time
from collections import deque
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter

from lac_robots import get_robot

from ..constants import DATASET_CMD
from .actor_critic import ActorCritic
from .ppo import PPO
from .symmetry import SymmetryContext, build_action_transform, build_group_transform, verify_involution

_CONSOLE_WIDTH = 80

# The episode return is also logged split into these two groups of reward terms. Terms that the
# config does not assign to a group count as lower body.
REWARD_GROUP_KEYS = ("lower_body", "upper_body")


def read_checkpoint_meta(path: str) -> dict:
    """Phase, iteration and curriculum state stored in a checkpoint (without building anything)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return {
        "phase": ckpt.get("phase"),
        "iteration": ckpt.get("current_learning_iteration"),
        "curriculum": ckpt.get("curriculum"),
    }


class ThreePhaseRunner:
    """Collects rollouts, runs the PPO update of the current phase, logs and saves checkpoints."""

    def __init__(
        self,
        env,
        train_cfg: dict,
        log_dir: str | None = None,
        device: str | torch.device = "cuda:0",
    ):
        self.cfg = train_cfg["runner"]
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.phase: str = train_cfg["phase"]
        self.device = device
        self.env = env

        self._configure_multi_gpu()
        # only rank 0 of a distributed run prints, logs and writes checkpoints
        self.disable_logs = self.is_distributed and self.global_rank != 0

        raw = env.unwrapped
        self.num_envs = raw.num_envs
        robot = get_robot(raw.cfg.robot_name)
        self._check_joint_order(raw, robot)

        obs_mgr = raw.observation_manager
        group_dim = obs_mgr.group_obs_dim
        self.num_policy_obs = int(group_dim["policy"][0])
        self.num_priv_obs = int(group_dim["priv"][0])
        self.num_priv_critic_obs = int(group_dim["priv_critic"][0])
        self.num_policy_hist_obs = int(group_dim["policy_hist"][0])

        policy_specs, _ = self._group_term_specs(obs_mgr, "policy")
        policy_frame_dims = tuple(d for _, d in policy_specs)
        if sum(policy_frame_dims) != robot.policy_frame_dim:
            raise ValueError(
                f"the policy observation frame has {sum(policy_frame_dims)} entries, "
                f"the robot specification says {robot.policy_frame_dim}"
            )

        actor_critic = ActorCritic(
            num_policy_obs=self.num_policy_obs,
            num_priv_obs=self.num_priv_obs,
            num_priv_critic_obs=self.num_priv_critic_obs,
            num_policy_hist_obs=self.num_policy_hist_obs,
            action_dim=int(raw.action_manager.total_action_dim),
            policy_frame_dims=policy_frame_dims,
            actor_hidden_dims=self.policy_cfg["actor_hidden_dims"],
            critic_hidden_dims=self.policy_cfg["critic_hidden_dims"],
            encoder_hidden_dims=self.policy_cfg["encoder_hidden_dims"],
            adapt_hidden_dims=self.policy_cfg["adapt_hidden_dims"],
            latent_dim=self.policy_cfg["latent_dim"],
            init_noise_std=self.policy_cfg["init_noise_std"],
            obs_normalization=self.policy_cfg["obs_normalization"],
        )

        multi_gpu_cfg = self._multi_gpu_cfg if self.is_distributed else None
        self.alg = PPO(
            actor_critic,
            phase=self.phase,
            num_learning_epochs=self.alg_cfg["num_learning_epochs"],
            num_mini_batches=self.alg_cfg["num_mini_batches"],
            estimator_num_mini_batches=self.alg_cfg.get("estimator_num_mini_batches", None),
            clip_param=self.alg_cfg["clip_param"],
            gamma=self.alg_cfg["gamma"],
            lam=self.alg_cfg["lam"],
            value_loss_coef=self.alg_cfg["value_loss_coef"],
            entropy_coef_start=self.alg_cfg["entropy_coef_start"],
            entropy_coef_end=self.alg_cfg["entropy_coef_end"],
            learning_rate=self.alg_cfg["learning_rate"],
            max_grad_norm=self.alg_cfg["max_grad_norm"],
            use_clipped_value_loss=self.alg_cfg["use_clipped_value_loss"],
            desired_kl=self.alg_cfg["desired_kl"],
            reg_lambda=self.alg_cfg["reg_lambda"],
            reg_ramp_ratio=self.alg_cfg["reg_ramp_ratio"],
            estimator_epochs=self.alg_cfg["estimator_epochs"],
            adaptive_lr_warmup_progress=self.alg_cfg["adaptive_lr_warmup_progress"],
            symmetry_loss_loc_weight=self.alg_cfg["symmetry_loss_loc_weight"],
            symmetry_loss_std_weight=self.alg_cfg["symmetry_loss_std_weight"],
            device=device,
            multi_gpu_cfg=multi_gpu_cfg,
        )

        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.adapt_num_steps_per_env = self.cfg.get("adapt_num_steps_per_env", self.num_steps_per_env)
        self.save_interval = self.cfg["save_interval"]
        # the storage is created again at the start of the phase, with that phase's rollout length
        self.alg.init_storage(self.num_envs, self.num_steps_per_env)

        self.reward_groups: dict[str, list[str]] = self.cfg.get("reward_groups", {})
        self._build_reward_index_map(raw)

        self.log_dir = log_dir
        self.writer: SummaryWriter | None = None
        if self.log_dir and not self.disable_logs:
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        self.tot_timesteps = 0
        self.tot_time = 0.0
        self.current_learning_iteration = 0

        if self.alg_cfg["symmetry_enabled"]:
            self._init_symmetry_transforms(raw, robot)

        env.reset()

    # ------------------------------------------------------------------
    # Setup from the environment
    # ------------------------------------------------------------------

    def _check_joint_order(self, raw_env, robot):
        """The joint order recorded in the robot specification must be the simulator's.

        Deployment builds the joint position / velocity observations in the recorded order,
        so a mismatch would silently break the deployed policy.
        """
        sim_names = list(raw_env.scene["robot"].joint_names)
        if robot.isaac_joint_names is None:
            if not self.disable_logs:
                print(
                    f"[WARN] {robot.name}: the simulator joint order is not recorded in the robot specification. "
                    f"Add it to lac_robots as isaac_joint_names:\n{sim_names}",
                    flush=True,
                )
            return
        if list(robot.isaac_joint_names) != sim_names:
            raise RuntimeError(
                f"{robot.name}: joint order of the simulator differs from isaac_joint_names in the robot "
                f"specification.\n  simulator:     {sim_names}\n  specification: {list(robot.isaac_joint_names)}"
            )

    @staticmethod
    def _group_term_specs(obs_mgr, group_name: str) -> tuple[list[tuple[str, int]], int]:
        """``(term name, per-frame size)`` of the terms of an observation group, and its history length."""
        term_cfgs = obs_mgr._group_obs_term_cfgs[group_name]
        h_set = {max(int(getattr(t, "history_length", 0) or 0), 1) for t in term_cfgs}
        if len(h_set) != 1:
            raise NotImplementedError(
                f"observation group {group_name!r} mixes history lengths {h_set}; one length per group is required"
            )
        hist = h_set.pop()
        specs = []
        for term_name, term_shape in zip(obs_mgr.active_terms[group_name], obs_mgr.group_obs_term_dim[group_name]):
            total = int(term_shape[0])
            assert total % hist == 0, f"term {term_name!r}: size {total} is not a multiple of the history {hist}"
            specs.append((term_name, total // hist))
        return specs, hist

    def _init_symmetry_transforms(self, raw_env, robot):
        """Build the mirror transform of every observation group and of the actions, and hand them to PPO."""
        obs_mgr = raw_env.observation_manager
        action_mgr = raw_env.action_manager

        asset_joint_names = list(raw_env.scene["robot"].joint_names)
        joint_action_term = action_mgr._terms[next(iter(action_mgr._terms))]
        action_joint_names = list(joint_action_term._joint_names)
        ctx = SymmetryContext(robot=robot, sim_joint_names=asset_joint_names, action_joint_names=action_joint_names)

        for group_name in ("policy", "priv", "priv_critic", "policy_hist"):
            specs, hist = self._group_term_specs(obs_mgr, group_name)
            transform = build_group_transform(specs, history_length=hist, ctx=ctx)
            transform = transform.to(self.device)
            setattr(self, f"_sym_{group_name}_transform", transform)
            if not self.disable_logs:
                print(
                    f"[Symmetry] {group_name} group: {len(specs)} terms x history {hist} "
                    f"-> {transform.perm.shape[0]} entries",
                    flush=True,
                )

        sym_action = build_action_transform(ctx).to(self.device)

        if not self.disable_logs:
            verify_involution(
                self._sym_policy_transform,
                torch.randn(2, self._sym_policy_transform.perm.shape[0], device=self.device),
                name="policy",
            )
            verify_involution(
                self._sym_priv_transform,
                torch.randn(2, self._sym_priv_transform.perm.shape[0], device=self.device),
                name="priv",
            )
            verify_involution(
                sym_action,
                torch.randn(2, sym_action.perm.shape[0], device=self.device),
                name="action",
            )
            print("[Symmetry] mirroring twice is the identity for policy / priv / action", flush=True)

        self.alg.set_symmetry_transforms(
            self._sym_policy_transform,
            self._sym_priv_transform,
            sym_action,
            policy_hist_transform=self._sym_policy_hist_transform,
            priv_critic_transform=self._sym_priv_critic_transform,
        )

    # ------------------------------------------------------------------
    # Multi-GPU
    # ------------------------------------------------------------------

    def _configure_multi_gpu(self):
        self.world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.is_distributed = self.world_size > 1
        self.local_rank = int(os.getenv("LOCAL_RANK", "0"))
        self.global_rank = int(os.getenv("RANK", "0"))
        self._multi_gpu_cfg = None

        if not self.is_distributed:
            return

        self._multi_gpu_cfg = {
            "global_rank": self.global_rank,
            "local_rank": self.local_rank,
            "world_size": self.world_size,
        }

        if not dist.is_initialized():
            # 30 min timeout instead of the 10 min default: after a swap event a rank can spend
            # many minutes loading trajectory files during the rollout, while the other ranks
            # already wait for it in a collective operation.
            dist.init_process_group(
                backend="nccl", rank=self.global_rank, world_size=self.world_size,
                timeout=timedelta(seconds=1800),
            )
        # LAC_GPU_OFFSET shifts the GPU index of all ranks (e.g. 2 to use GPUs 2, 3, ...). The
        # train script and the PPO DistributedDataParallel wrappers use the same device.
        gpu = self.local_rank + int(os.getenv("LAC_GPU_OFFSET", "0"))
        torch.cuda.set_device(gpu)
        print(f"[DDP] Rank {self.global_rank}/{self.world_size} on cuda:{gpu} "
              f"(local_rank {self.local_rank} + LAC_GPU_OFFSET {os.getenv('LAC_GPU_OFFSET', '0')})", flush=True)

    # ------------------------------------------------------------------
    # Reward groups (logging only)
    # ------------------------------------------------------------------

    def _build_reward_index_map(self, raw_env):
        term_names = raw_env.reward_manager.active_terms
        name_to_idx = {name: idx for idx, name in enumerate(term_names)}
        self._group_indices: dict[str, list[int]] = {k: [] for k in REWARD_GROUP_KEYS}
        for group_key, term_list in self.reward_groups.items():
            if group_key not in self._group_indices:
                continue
            for name in term_list:
                if name in name_to_idx:
                    self._group_indices[group_key].append(name_to_idx[name])
        assigned: set[int] = set()
        for idxs in self._group_indices.values():
            assigned.update(idxs)
        for idx in range(len(term_names)):
            if idx not in assigned:
                self._group_indices["lower_body"].append(idx)

    def _split_rewards(self, raw_env) -> dict[str, torch.Tensor]:
        """Per-group reward sums for logging. Returns {group: (N,)} tensors."""
        step_reward = raw_env.reward_manager._step_reward
        dt = raw_env.step_dt
        result: dict[str, torch.Tensor] = {}
        for key in REWARD_GROUP_KEYS:
            indices = self._group_indices.get(key, [])
            if indices:
                idx_t = torch.tensor(indices, device=step_reward.device, dtype=torch.long)
                result[key] = step_reward[:, idx_t].sum(dim=-1) * dt
            else:
                result[key] = torch.zeros(step_reward.shape[0], device=step_reward.device)
        return result

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------

    def _freeze_obs_normalizers(self):
        """Stop the observation normalizers from updating their statistics.

        Called at the start of the adapt and finetune phases, which keep the statistics of
        the train phase. Only the normalizers are put in eval mode.
        """
        from rsl_rl.networks.normalization import EmpiricalNormalization

        for m in self.alg.actor_critic.modules():
            if isinstance(m, EmpiricalNormalization):
                m.eval()
        print("[INFO] Observation normalizers frozen.", flush=True)

    def _split_obs(self, obs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The four observation groups, on the training device."""
        return (
            obs["policy"].to(self.device),
            obs["priv"].to(self.device),
            obs["policy_hist"].to(self.device),
            obs["priv_critic"].to(self.device),
        )

    def _get_obs(self):
        return self._split_obs(self.env.unwrapped.observation_manager.compute())

    # ------------------------------------------------------------------
    # Desynchronization of the environments
    # ------------------------------------------------------------------

    def desync_envs(self):
        """Spread the environments over the episode so that they do not all reset together.

        With a policy that rarely falls, environments that start together keep resetting
        together, and the losses oscillate with the episode period. The episode counters are
        randomized and one full episode is simulated with the current policy, so that every
        environment has been reset at least once since; the data is discarded.

        Runs at the start of the adapt and finetune phases, and should be called before
        :meth:`learn` when a train phase is resumed (a fresh train phase desynchronizes
        itself through early falls).
        """
        raw = self.env.unwrapped
        max_ep_steps = int(raw.max_episode_length)

        raw.episode_length_buf = torch.randint_like(
            raw.episode_length_buf, high=max_ep_steps,
        )

        warmup_steps = max_ep_steps
        print(
            f"[INFO] Desync: randomized the episode counters, running {warmup_steps} steps...",
            flush=True,
        )
        with torch.inference_mode():
            policy_obs, priv_obs, policy_hist_obs, priv_critic_obs = self._get_obs()
            for _ in range(warmup_steps):
                actions, _ = self.alg.act(policy_obs, priv_obs, policy_hist_obs, priv_critic_obs)
                step_ret = self.env.step(actions)
                policy_obs, priv_obs, policy_hist_obs, priv_critic_obs = self._split_obs(step_ret[0])

        print("[INFO] Desync complete.", flush=True)

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def learn(self, num_learning_iterations: int):
        """Run the phase this runner was built for.

        ``num_learning_iterations`` is the length of the whole phase. When the phase is being
        resumed, the length stored in the checkpoint is used and only the rest is run.
        """
        self._run_phase(self.phase, num_learning_iterations)

    def _run_phase(self, phase: str, num_iterations: int):
        self.alg.phase = phase
        self.phase = phase

        num_steps = self.adapt_num_steps_per_env if phase == "adapt" else self.num_steps_per_env
        print(f"[INFO] {phase} phase rollout length: {num_steps} steps", flush=True)
        self.alg.init_storage(self.num_envs, num_steps)

        if phase in ("adapt", "finetune"):
            self.desync_envs()

        policy_obs, priv_obs, policy_hist_obs, priv_critic_obs = self._get_obs()
        self.alg.actor_critic.train()

        # The observation statistics are learned in the train phase and frozen afterwards.
        if phase in ("adapt", "finetune"):
            self._freeze_obs_normalizers()
        else:
            self.alg.actor_critic.update_normalization(policy_obs, priv_obs, policy_hist_obs, priv_critic_obs)

        rewbuffer_total = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        rewbuffer_group = {k: deque(maxlen=100) for k in REWARD_GROUP_KEYS}

        running_return = torch.zeros(self.num_envs, device=self.device)
        running_return_group = {
            k: torch.zeros(self.num_envs, device=self.device) for k in REWARD_GROUP_KEYS
        }
        running_len = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        # is_init[t] marks the first step of an episode: the environment was done at step t - 1.
        prev_dones = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        # The schedules (entropy coefficient, regularization weight, learning-rate warm-up)
        # depend on the progress through the phase, measured from the iteration the phase
        # began at over its full length. A resumed phase keeps both from the checkpoint, so
        # the schedules continue where they stopped.
        if getattr(self, "_resume_same_phase", False):
            phase_begin = int(getattr(self, "_phase_begin_iter", 0))
            phase_total = getattr(self, "_phase_total_iterations", None)
            if phase_total is None:
                phase_total = int(num_iterations)
                print(
                    f"[RESUME] '{phase}': the checkpoint does not record the phase length; "
                    f"using {phase_total}, which must be the length the phase was started with.",
                    flush=True,
                )
            else:
                phase_total = int(phase_total)
                if int(num_iterations) != phase_total:
                    print(
                        f"[RESUME] '{phase}': ignoring the requested length {num_iterations}; "
                        f"the phase was started with {phase_total} iterations.",
                        flush=True,
                    )
            self._resume_same_phase = False
            print(
                f"[RESUME] '{phase}': begin={phase_begin}, total={phase_total}, "
                f"resuming at iteration {self.current_learning_iteration}, "
                f"{max(phase_begin + phase_total - self.current_learning_iteration, 0)} iterations remaining.",
                flush=True,
            )
        else:
            phase_begin = self.current_learning_iteration
            phase_total = int(num_iterations)
        self._phase_begin_iter = phase_begin
        self._phase_total_iterations = phase_total

        start_iter = phase_begin
        total_iters = phase_begin + phase_total

        obs_buffer = torch.zeros(
            num_steps, self.num_envs, policy_obs.shape[-1], device=self.device,
        )
        priv_obs_buffer = torch.zeros(
            num_steps, self.num_envs, priv_obs.shape[-1], device=self.device,
        )
        policy_hist_buffer = torch.zeros(num_steps, self.num_envs, policy_hist_obs.shape[-1], device=self.device)
        priv_critic_obs_buffer = torch.zeros(num_steps, self.num_envs, priv_critic_obs.shape[-1], device=self.device)

        for it in range(self.current_learning_iteration, total_iters):
            start = time.time()

            progress = (it - start_iter) / max(phase_total, 1)
            self.alg.step_schedule(progress)

            # -- rollout --
            with torch.inference_mode():
                for step in range(num_steps):
                    obs_buffer[step].copy_(policy_obs)
                    priv_obs_buffer[step].copy_(priv_obs)
                    policy_hist_buffer[step].copy_(policy_hist_obs)
                    priv_critic_obs_buffer[step].copy_(priv_critic_obs)

                    is_init = prev_dones.clone()

                    actions, step_info = self.alg.act(policy_obs, priv_obs, policy_hist_obs, priv_critic_obs)

                    step_ret = self.env.step(actions)
                    policy_obs, priv_obs, policy_hist_obs, priv_critic_obs = self._split_obs(step_ret[0])
                    if phase == "train":
                        self.alg.actor_critic.update_normalization(policy_obs, priv_obs, policy_hist_obs, priv_critic_obs)
                    rewards_total = step_ret[1].to(self.device)

                    if len(step_ret) > 4:
                        dones = (step_ret[2] | step_ret[3]).to(self.device)
                        infos = dict(step_ret[4]) if isinstance(step_ret[4], dict) else {}
                        infos["time_outs"] = step_ret[3].to(self.device)
                    else:
                        dones = step_ret[2].to(self.device)
                        infos = step_ret[3] if len(step_ret) > 3 else {}

                    rew_scalar = rewards_total.squeeze(-1) if rewards_total.dim() > 1 else rewards_total
                    self.alg.process_env_step(
                        step_info, rew_scalar, dones, infos, is_init=is_init,
                    )

                    prev_dones = dones.bool()

                    rewards_split = self._split_rewards(self.env.unwrapped)

                    running_return += rew_scalar
                    for key in REWARD_GROUP_KEYS:
                        running_return_group[key] += rewards_split[key]
                    running_len += 1

                    done_ids = dones.nonzero(as_tuple=False).flatten()
                    if len(done_ids) > 0:
                        for i in done_ids.cpu().numpy():
                            rewbuffer_total.append(running_return[i].item())
                            lenbuffer.append(running_len[i].item())
                            for key in REWARD_GROUP_KEYS:
                                rewbuffer_group[key].append(running_return_group[key][i].item())
                        running_return[done_ids] = 0.0
                        for key in REWARD_GROUP_KEYS:
                            running_return_group[key][done_ids] = 0.0
                        running_len[done_ids] = 0

                        # Keep the environments desynchronized: start the episode counter of
                        # the environments that just reset at a random value. When many reset
                        # at once (at least 20 %) the value is drawn from the whole episode,
                        # otherwise from its first tenth, which shortens episodes only little.
                        raw = self.env.unwrapped
                        max_ep = int(raw.max_episode_length)
                        n_reset = len(done_ids)
                        if n_reset >= int(self.num_envs * 0.2):
                            high = max_ep
                        else:
                            high = max(max_ep // 10, 1)
                        raw.episode_length_buf[done_ids] = torch.randint(
                            0, high, (n_reset,),
                            device=raw.episode_length_buf.device,
                        )

            collect_elapsed = time.time() - start

            # -- returns --
            policy_obs, priv_obs, policy_hist_obs, priv_critic_obs = self._get_obs()
            self.alg.set_obs_buffers(obs_buffer, priv_obs_buffer, policy_hist_buffer, priv_critic_obs_buffer)
            self.alg.compute_returns(policy_obs, priv_obs, priv_critic_obs)

            # -- update --
            loss_dict = self.alg.update()
            elapsed = time.time() - start

            self.tot_timesteps += num_steps * self.num_envs
            self.tot_time += elapsed
            self.current_learning_iteration = it + 1

            self._log_iteration(
                it, total_iters, elapsed, collect_elapsed,
                loss_dict, rewbuffer_total, lenbuffer, rewbuffer_group,
            )
            self._log_extras(it + 1)

            if self.log_dir and (it + 1) % self.save_interval == 0 and not self.disable_logs:
                self.save(os.path.join(self.log_dir, f"model_{it + 1}.pt"))

        if self.writer is not None:
            self.writer.flush()

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log_iteration(
        self, it, total_iters, elapsed, collect_elapsed,
        loss_dict, rewbuffer_total, lenbuffer, rewbuffer_group,
    ):
        if self.disable_logs:
            return
        learn_elapsed = elapsed - collect_elapsed
        # rollout length of the current phase
        cur_num_steps = self.alg.storage.num_steps if self.alg.storage is not None else self.num_steps_per_env
        fps = int(cur_num_steps * self.num_envs / elapsed) if elapsed > 0 else 0
        mean_rew = statistics.mean(rewbuffer_total) if rewbuffer_total else 0.0
        mean_len = statistics.mean(lenbuffer) if lenbuffer else 0.0
        step = it + 1
        pad = 35

        def cline(s: str):
            print(s.center(_CONSOLE_WIDTH), flush=True)

        cline("")
        cline(f"[{self.phase}] Learning iteration {step}/{total_iters}")
        cline(f"Computation: {fps} steps/s (collection: {collect_elapsed:.3f}s, learning: {learn_elapsed:.3f}s)")

        surr = loss_dict.get("surrogate", 0.0)
        val = loss_dict.get("value", 0.0)
        ent = loss_dict.get("entropy", 0.0)
        kl = loss_dict.get("kl", 0.0)
        reg = loss_dict.get("reg", 0.0)
        adapt = loss_dict.get("adapt", 0.0)
        sym_loc = loss_dict.get("sym_loc", 0.0)
        sym_std = loss_dict.get("sym_std", 0.0)

        # the action std is a parameter of the actor (unwrap DistributedDataParallel if needed)
        actor = (
            self.alg.actor_critic.teacher_actor if self.phase == "train"
            else self.alg.actor_critic.student_actor
        )
        actor_base = (
            actor.module if isinstance(actor, torch.nn.parallel.DistributedDataParallel) else actor
        )
        mean_std = actor_base.std.mean().item()
        print(
            f"  surr={surr:.4f} val={val:.4f} ent={ent:.4f} kl={kl:.4f} "
            f"reg={reg:.4f} adapt={adapt:.4f} lr={self.alg.learning_rate:.2e} "
            f"std={mean_std:.3f} ent_coef={self.alg.entropy_coef:.4f} "
            f"sym_loc={sym_loc:.4f} sym_std={sym_std:.4f}",
            flush=True,
        )
        for key in REWARD_GROUP_KEYS:
            mr = statistics.mean(rewbuffer_group[key]) if rewbuffer_group[key] else 0.0
            print(f"  [{key}] rew={mr:.2f}", flush=True)

        print(f"{'Mean reward:':>{pad}} {mean_rew:.2f}", flush=True)
        print(f"{'Mean episode length:':>{pad}} {mean_len:.2f}", flush=True)
        print(f"{'Total timesteps:':>{pad}} {self.tot_timesteps}", flush=True)
        eta_s = (self.tot_time / max(it + 1, 1)) * (total_iters - (it + 1))
        print(f"{'ETA:':>{pad}} {time.strftime('%H:%M:%S', time.gmtime(eta_s))}", flush=True)
        print("-" * _CONSOLE_WIDTH, flush=True)

        if self.writer is not None:
            self.writer.add_scalar("Reward/total", mean_rew, step)
            self.writer.add_scalar("Episode/length", mean_len, step)
            self.writer.add_scalar("Perf/fps", fps, step)
            self.writer.add_scalar("Perf/collect_time", collect_elapsed, step)
            self.writer.add_scalar("Perf/learn_time", learn_elapsed, step)
            self.writer.add_scalar("Perf/total_timesteps", self.tot_timesteps, step)
            self.writer.add_scalar("Loss/surrogate", surr, step)
            self.writer.add_scalar("Loss/value", val, step)
            self.writer.add_scalar("Loss/entropy", ent, step)
            self.writer.add_scalar("Loss/kl", kl, step)
            self.writer.add_scalar("Loss/reg", reg, step)
            self.writer.add_scalar("Loss/adapt", adapt, step)
            self.writer.add_scalar("Loss/sym_loc", sym_loc, step)
            self.writer.add_scalar("Loss/sym_std", sym_std, step)
            self.writer.add_scalar("Policy/lr", self.alg.learning_rate, step)
            self.writer.add_scalar("Policy/noise_std", mean_std, step)
            self.writer.add_scalar("Policy/reg_lambda", self.alg.reg_lambda, step)
            self.writer.add_scalar("Policy/entropy_coef", self.alg.entropy_coef, step)
            for key in REWARD_GROUP_KEYS:
                mr = statistics.mean(rewbuffer_group[key]) if rewbuffer_group[key] else 0.0
                self.writer.add_scalar(f"Reward/{key}", mr, step)

    def _log_extras(self, step: int):
        if self.writer is None:
            return
        raw = self.env.unwrapped
        log_dict = raw.extras.get("log", {})
        for key, value in log_dict.items():
            if isinstance(value, torch.Tensor):
                value = value.item() if value.numel() == 1 else value.mean().item()
            if isinstance(value, (int, float)):
                tag = key.replace("/", "_")
                self.writer.add_scalar(f"Env/{tag}", value, step)

    # ------------------------------------------------------------------
    # Checkpoints
    # ------------------------------------------------------------------

    def _get_unwrapped_state_dict(self) -> dict:
        """State dict of the actor-critic with the DistributedDataParallel wrappers removed from the keys."""
        from collections import OrderedDict
        ac = self.alg.actor_critic
        state = OrderedDict()
        for name, child in ac.named_children():
            if isinstance(child, torch.nn.parallel.DistributedDataParallel):
                for k, v in child.module.state_dict().items():
                    state[f"{name}.{k}"] = v
            else:
                for k, v in child.state_dict().items():
                    state[f"{name}.{k}"] = v
        # parameters registered directly on the actor-critic, if any
        for name, param in ac.named_parameters(recurse=False):
            state[name] = param.data
        return state

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        # saved without the DistributedDataParallel wrappers, so that the checkpoint loads on
        # any number of GPUs
        ac_state = self._get_unwrapped_state_dict()
        dataset_cfg = self.env.unwrapped.command_manager.get_term(DATASET_CMD).cfg

        ckpt = {
            "actor_critic": ac_state,
            "opt_teacher": self.alg.opt_teacher.state_dict(),
            "opt_student": self.alg.opt_student.state_dict(),
            "opt_critic": self.alg.opt_critic.state_dict(),
            "opt_estimator": self.alg.opt_estimator.state_dict(),
            "learning_rate": self.alg.learning_rate,
            "reg_lambda": self.alg.reg_lambda,
            "entropy_coef": self.alg.entropy_coef,
            "progress": self.alg.progress,
            "phase": self.phase,
            "current_learning_iteration": self.current_learning_iteration,
            "tot_timesteps": self.tot_timesteps,
            "tot_time": self.tot_time,
            "phase_begin_iter": int(getattr(self, "_phase_begin_iter", 0)),
            "phase_total_iterations": (
                int(self._phase_total_iterations)
                if getattr(self, "_phase_total_iterations", None) is not None
                else None
            ),
            # highest open bin of the two load ladders (of this process's environments)
            "curriculum": {
                "force_peak_max_bin": int(dataset_cfg.force_peak_max_bin),
                "couple_peak_max_bin": int(dataset_cfg.couple_peak_max_bin),
            },
        }
        torch.save(ckpt, path)
        print(f"[INFO] Saved checkpoint: {path} (phase={self.phase})", flush=True)

    def load(self, path: str):
        """Load a checkpoint: weights only if it is from another phase, full resume if from this phase."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)

        ac_state = ckpt.get("actor_critic", ckpt)
        # Each child module is loaded strictly from its own keys. A child without any key in
        # the checkpoint keeps its initialization; keys that belong to no child are ignored.
        ac = self.alg.actor_critic
        for name, child in ac.named_children():
            prefix = f"{name}."
            child_state = {k[len(prefix):]: v for k, v in ac_state.items() if k.startswith(prefix)}
            if child_state:
                target = child.module if isinstance(child, torch.nn.parallel.DistributedDataParallel) else child
                target.load_state_dict(child_state, strict=True)
        for name, param in ac.named_parameters(recurse=False):
            if name in ac_state:
                param.data.copy_(ac_state[name])

        saved_phase = ckpt.get("phase")

        if saved_phase == "train" and self.phase in ("adapt", "finetune"):
            print("[INFO] Loading from train checkpoint: hard-copying teacher to student.", flush=True)
            self.alg.actor_critic.hard_copy_teacher_to_student()

        if saved_phase == self.phase:
            if "opt_teacher" in ckpt and self.phase == "train":
                self.alg.opt_teacher.load_state_dict(ckpt["opt_teacher"])
            if "opt_student" in ckpt and self.phase == "finetune":
                self.alg.opt_student.load_state_dict(ckpt["opt_student"])
            if "opt_critic" in ckpt:
                self.alg.opt_critic.load_state_dict(ckpt["opt_critic"])
            if "opt_estimator" in ckpt:
                self.alg.opt_estimator.load_state_dict(ckpt["opt_estimator"])
            if "learning_rate" in ckpt:
                self.alg.learning_rate = ckpt["learning_rate"]
            if "reg_lambda" in ckpt:
                self.alg.reg_lambda = ckpt["reg_lambda"]
            if "entropy_coef" in ckpt:
                self.alg.entropy_coef = ckpt["entropy_coef"]
            if "progress" in ckpt:
                self.alg.progress = ckpt["progress"]
            self.current_learning_iteration = ckpt.get("current_learning_iteration", 0)
            self.tot_timesteps = ckpt.get("tot_timesteps", 0)
            self.tot_time = ckpt.get("tot_time", 0.0)
            self._resume_same_phase = True
            self._phase_begin_iter = int(ckpt.get("phase_begin_iter", 0))
            self._phase_total_iterations = ckpt.get("phase_total_iterations", None)
            print(
                f"[RESUME] same-phase '{self.phase}' checkpoint loaded: "
                f"iter={self.current_learning_iteration}, "
                f"phase_begin={self._phase_begin_iter}, "
                f"phase_total={self._phase_total_iterations}.",
                flush=True,
            )
        else:
            self.current_learning_iteration = 0
            self.tot_timesteps = 0
            self.tot_time = 0.0

    @property
    def resumed_same_phase(self) -> bool:
        """True between loading a checkpoint of this runner's own phase and the start of :meth:`learn`."""
        return bool(getattr(self, "_resume_same_phase", False))

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def get_inference_policy(self, device=None):
        """A function ``observations -> mean action``: the teacher if this runner's phase is ``train``, else the student."""
        self.alg.actor_critic.eval()
        if device is not None:
            self.alg.actor_critic.to(device)

        ac = self.alg.actor_critic
        phase = self.phase

        def _policy(obs):
            return ac.act_inference(
                obs["policy"], priv_obs=obs["priv"], phase=phase, policy_hist_obs=obs["policy_hist"],
            )

        return _policy
