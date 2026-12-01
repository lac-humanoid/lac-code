"""Command terms of the LAC task: playback of the augmentation dataset.

:class:`DatasetCommand` is the centre of the environment. Every episode it plays back
trajectories of the augmentation dataset (see :mod:`lac_training.mdp.dataset`). For the
current frame it

* provides the command the policy observes: reference waist pose, base height, a base
  velocity command sampled per trajectory, and the commanded stiffness;
* applies the external forces and couples of the trajectory to the robot;
* provides the *compliant* targets the rewards track: the motion the data generator solved
  for under that load and that stiffness.

The term also owns the sampling of trajectories into the GPU buffer (swap events) and the
state of the load curriculum.

:class:`ArmReferenceCommand` exposes the reference arm pose of the same trajectory frame.

Frames and names
----------------
* ``cmd_*`` / reference: the motion the user commands. ``sol_*`` / compliant: the response to
  the load. For the base velocity the dataset stores only the response ``sol_v`` (the velocity
  that yields to the load); the tracked target is ``sampled command + sol_v``.
* Forces and couples are stored in the yaw-aligned base frame and applied at the centre of
  mass of the loaded link.
* ``walk_mode`` is 0 when all three components of the target velocity are within the stand
  thresholds and 1 otherwise. While it is 0 the target velocity is set to zero.
"""

from __future__ import annotations

import os
import pathlib
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import GREEN_ARROW_X_MARKER_CFG, RED_ARROW_X_MARKER_CFG
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz, quat_mul, yaw_quat

from .dataset import NUM_STIFFNESS_GROUPS, ActiveBuffer, load_active_buffer

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# value of the entry-switch step that means "do not switch"
_SWITCH_NEVER = torch.iinfo(torch.long).max

_debug_draw_interface = None


def _get_debug_draw_interface():
    global _debug_draw_interface
    if _debug_draw_interface is None:
        try:
            import isaacsim.util.debug_draw._debug_draw as _omni_debug_draw

            _debug_draw_interface = _omni_debug_draw.acquire_debug_draw_interface()
        except Exception:
            pass
    return _debug_draw_interface


@configclass
class VelocityRanges:
    """Sampling ranges of the base velocity command."""

    lin_vel_x: tuple[float, float] = (-0.5, 0.5)
    lin_vel_y: tuple[float, float] = (-0.5, 0.5)
    ang_vel_z: tuple[float, float] = (-0.5, 0.5)


class DatasetCommand(CommandTerm):
    """Plays back dataset trajectories: commands, external loads and compliant targets."""

    cfg: DatasetCommandCfg

    def __init__(self, cfg: DatasetCommandCfg, env: "ManagerBasedRLEnv"):
        self.height_plane_visualizer = None
        self.goal_vel_visualizer = None
        self.current_vel_visualizer = None
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]

        self._num_points: int = len(cfg.force_point_links)
        self._num_waist: int = len(cfg.waist_joint_names)
        self._num_arm: int = len(cfg.arm_joint_names)
        if not (len(cfg.force_point_names) == len(cfg.force_point_groups) == self._num_points):
            raise ValueError("force_point_names, force_point_links and force_point_groups must have the same length")

        # The trajectory sampler uses its own random generator. With a seed set in the
        # environment config the selection is reproducible; without one every process draws
        # from OS entropy, which keeps the ranks of a multi-GPU run independent.
        seed = getattr(getattr(env, "cfg", None), "seed", None)
        self._swap_rng = np.random.default_rng(None if seed is None else seed + 2)

        self.data: ActiveBuffer = load_active_buffer(
            cfg.dataset_dirs,
            list(cfg.arm_joint_names),
            list(cfg.waist_joint_names),
            self._num_points,
            self.device,
            n=int(cfg.active_buffer_size),
            cache_capacity=cfg.file_cache_capacity,
            prewarm=bool(cfg.file_cache_prewarm),
        )
        self._swap_step_counter: int = 0
        # round-robin queues of file indices, one per data source ("force" / "couple")
        self._swap_files_pools: dict[str, np.ndarray] = {}
        self._swap_event_count: int = 0

        # static per-trajectory sampling features (see _sampling_features)
        self._traj_log_stiffness_score = self._precompute_stiffness_scores()
        self._traj_active_mask: np.ndarray | None = None
        self._traj_location_logscore: np.ndarray | None = None
        if cfg.location_sampling_enabled:
            self._traj_location_logscore, self._traj_active_mask = self._precompute_location_scores()

        # how often each trajectory was a candidate / was drawn (per process; summed over
        # ranks when saved)
        _n_total = int(self.data.manifest.total_traj)
        self._traj_visit_count = np.zeros(_n_total, dtype=np.int64)
        self._traj_candidate_count = np.zeros(_n_total, dtype=np.int64)

        # body index of every force point
        self._force_body_ids: list[int] = []
        for link_name in cfg.force_point_links:
            try:
                self._force_body_ids.append(self.robot.body_names.index(link_name))
            except ValueError as exc:
                raise ValueError(
                    f"force point link '{link_name}' not found in robot.body_names; "
                    f"available: {self.robot.body_names}"
                ) from exc
        print(
            "[DatasetCommand] force points: "
            + ", ".join(
                f"{cfg.force_point_names[j]}({cfg.force_point_links[j]})=body {self._force_body_ids[j]}"
                for j in range(self._num_points)
            )
        )

        n = self.num_envs
        # command: [walk_mode, waist reference (num_waist), base height, vx, vy, yaw rate]
        self._command = torch.zeros(n, 5 + self._num_waist, device=self.device)
        # slot of the active buffer each environment is playing, and steps since reset
        self.episode_idx = torch.zeros(n, dtype=torch.long, device=self.device)
        self.step_count = torch.zeros(n, dtype=torch.long, device=self.device)
        # An episode plays `entries_per_episode` trajectories back to back. The frame index is
        # step_count - _frame_base; _frame_base moves to the switch step when the environment
        # switches to its next trajectory.
        self._entry_frames: int = int(self.data.episode_length)
        self._frame_base = torch.zeros(n, dtype=torch.long, device=self.device)
        self._switch_step = torch.full((n,), _SWITCH_NEVER, dtype=torch.long, device=self.device)
        self._switch_diag_printed: bool = False
        if int(cfg.entries_per_episode) > 1:
            assert self.data.n == int(cfg.entries_per_episode) * n, (
                f"active_buffer_size must be entries_per_episode * num_envs "
                f"(= {int(cfg.entries_per_episode) * n}), got {self.data.n}"
            )

        self._sampled_vx = torch.zeros(n, device=self.device)
        self._sampled_vy = torch.zeros(n, device=self.device)
        self._sampled_yaw = torch.zeros(n, device=self.device)
        self._target_vx = torch.zeros(n, device=self.device)
        self._target_vy = torch.zeros(n, device=self.device)
        self._target_yaw = torch.zeros(n, device=self.device)

        self._walk_mode = torch.ones(n, device=self.device)
        self._sol_vx = torch.zeros(n, device=self.device)
        self._sol_vy = torch.zeros(n, device=self.device)
        self._sol_yaw = torch.zeros(n, device=self.device)
        self._sol_height = torch.zeros(n, device=self.device)
        self._sol_waist_joints = torch.zeros(n, self._num_waist, device=self.device)
        self._sol_arm_joints = torch.zeros(n, self._num_arm, device=self.device)

        self._force_per_point = torch.zeros(n, self._num_points, 3, device=self.device)
        self._torque_per_point = torch.zeros(n, self._num_points, 3, device=self.device)
        self._stiffness_per_group = torch.zeros(n, 2 * NUM_STIFFNESS_GROUPS, device=self.device)
        self._active_mask = torch.zeros(n, self._num_points, dtype=torch.bool, device=self.device)

        # diagnostics of the last swap event (logged by the command manager)
        self.metrics["sampling_drawn_score_mean"] = torch.zeros(n, device=self.device)
        self.metrics["sampling_candidate_score_mean"] = torch.zeros(n, device=self.device)
        self.metrics["sampling_candidate_pool"] = torch.zeros(n, device=self.device)
        if cfg.location_sampling_enabled:
            for _ln in cfg.force_point_names:
                self.metrics[f"sampling_loc_drawn_{_ln}"] = torch.zeros(n, device=self.device)
            self.metrics["sampling_loc_hand_share"] = torch.zeros(n, device=self.device)
            self.metrics["sampling_loc_hottest_clone"] = torch.zeros(n, device=self.device)
        self.metrics["sampling_drawn_couple_share"] = torch.zeros(n, device=self.device)
        self.metrics["sampling_candidate_couple_share"] = torch.zeros(n, device=self.device)

        self._num_force_peak_bins: int = len(cfg.force_peak_bin_edges) - 1
        self._num_couple_peak_bins: int = len(cfg.couple_peak_bin_edges) - 1
        self._global_ids_by_bin: list[np.ndarray] = []
        self._global_ids_by_couple_bin: list[np.ndarray] = []
        self._allowed_global_ids_pool: np.ndarray | None = None

        # Every file must hold trajectories of one source only (force or couple): files are
        # picked per source.
        _mf = self.data.manifest
        _couple_per_file = np.bincount(
            _mf.file_idx_per_traj,
            weights=np.asarray(_mf.couple_only, dtype=np.float64),
            minlength=_mf.num_files,
        ).astype(np.int64)
        self._file_is_couple: np.ndarray = _couple_per_file == _mf.traj_per_file
        self._traj_is_couple: np.ndarray = np.asarray(_mf.couple_only, dtype=bool)
        _mixed = (_couple_per_file > 0) & ~self._file_is_couple
        if _mixed.any():
            bad = [str(_mf.file_paths_abs[i]) for i in np.flatnonzero(_mixed)[:5]]
            raise ValueError(
                f"files must contain either force or couple trajectories, not both; "
                f"{int(_mixed.sum())} mixed files, e.g. {bad}"
            )
        _quotas = cfg.swap_files_per_source
        if len(_quotas) != 2:
            raise ValueError(f"swap_files_per_source must be (n_force, n_couple), got {_quotas}")
        _qf, _qc = int(_quotas[0]), int(_quotas[1])
        if _qf <= 0 and _qc <= 0:
            raise ValueError("swap_files_per_source is all-zero: no files would ever be picked")
        if _qf > 0 and not (~self._file_is_couple).any():
            raise ValueError("swap_files_per_source asks for force files but the dataset has none")
        if _qc > 0 and not self._file_is_couple.any():
            raise ValueError("swap_files_per_source asks for couple files but the dataset has none")

        self._compute_curriculum_bins()

        if self.num_force_trajectories == 0 and self.num_couple_trajectories == 0:
            raise ValueError("the dataset contains no trajectories")
        if self.num_force_trajectories > 0 and self._global_ids_by_bin[0].size == 0:
            raise ValueError(
                "force bin 0 is empty; adjust force_peak_bin_edges to the peak-force distribution of the dataset"
            )
        if self.num_couple_trajectories > 0 and self._global_ids_by_couple_bin[0].size == 0:
            raise ValueError(
                "couple bin 0 is empty; adjust couple_peak_bin_edges to the peak-couple distribution of the dataset"
            )
        self.last_curriculum_advance_step: int = -cfg.load_curriculum_cooldown

        # initial fill of the buffer from the bins that are open at the start
        self._do_buffer_swap()
        self.data.load_stale_slots(torch.arange(self.data.n, device=self.device))
        print(
            f"[DatasetCommand] initial fill: force bins {int(cfg.force_peak_min_bin)}.."
            f"{int(cfg.force_peak_max_bin)}, couple bins {int(cfg.couple_peak_min_bin)}.."
            f"{int(cfg.couple_peak_max_bin)}, allowed trajectories={self._allowed_global_ids_pool.size}"
        )

    # ------------------------------------------------------------------
    # Load curriculum
    # ------------------------------------------------------------------

    @property
    def num_force_trajectories(self) -> int:
        return sum(int(ids.size) for ids in self._global_ids_by_bin)

    @property
    def num_couple_trajectories(self) -> int:
        return sum(int(ids.size) for ids in self._global_ids_by_couple_bin)

    def _compute_curriculum_bins(self) -> None:
        """Sort force trajectories by peak force and couple trajectories by peak couple into their bins."""
        mf = self.data.manifest
        is_couple = np.asarray(mf.couple_only, dtype=bool)
        self._global_ids_by_bin = mf.bin_trajectories(
            mf.peak_hand_force, tuple(float(x) for x in self.cfg.force_peak_bin_edges), member_mask=~is_couple
        )
        self._global_ids_by_couple_bin = mf.bin_trajectories(
            mf.peak_hand_couple, tuple(float(x) for x in self.cfg.couple_peak_bin_edges), member_mask=is_couple
        )
        counts = ", ".join(f"{b}:{ids.size}" for b, ids in enumerate(self._global_ids_by_bin))
        print(f"[DatasetCommand] force trajectories per bin: {counts}")
        ccounts = ", ".join(f"{b}:{ids.size}" for b, ids in enumerate(self._global_ids_by_couple_bin))
        print(f"[DatasetCommand] couple trajectories per bin: {ccounts}")
        self.rebuild_allowed_pool()

    def rebuild_allowed_pool(self) -> None:
        """Recompute the trajectories allowed by the open bins of both ladders.

        The round-robin file queues are reset only if the set of eligible files changed.
        Opening a bin usually changes which trajectories are eligible but not which files,
        and resetting the queues on every call would turn the round robin into random picks.
        """
        old_files = (
            np.unique(self.data.manifest.file_idx_per_traj[self._allowed_global_ids_pool])
            if self._allowed_global_ids_pool is not None
            else None
        )
        min_b = max(int(self.cfg.force_peak_min_bin), 0)
        min_b = min(min_b, self._num_force_peak_bins - 1)
        min_c = max(int(self.cfg.couple_peak_min_bin), 0)
        min_c = min(min_c, self._num_couple_peak_bins - 1)

        max_b = min(int(self.cfg.force_peak_max_bin), self._num_force_peak_bins - 1)
        max_b = max(max_b, min_b)
        parts = [self._global_ids_by_bin[b] for b in range(min_b, max_b + 1)]
        max_c = min(int(self.cfg.couple_peak_max_bin), self._num_couple_peak_bins - 1)
        max_c = max(max_c, min_c)
        parts += [self._global_ids_by_couple_bin[b] for b in range(min_c, max_c + 1)]
        self._allowed_global_ids_pool = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
        if self._allowed_global_ids_pool.size == 0:
            raise RuntimeError(
                f"no trajectories in the open bins (force {min_b}..{max_b}, couple {min_c}..{max_c})"
            )
        new_files = np.unique(self.data.manifest.file_idx_per_traj[self._allowed_global_ids_pool])
        if old_files is None or not np.array_equal(old_files, new_files):
            self._swap_files_pools = {}

    # ------------------------------------------------------------------
    # Quantities read by observations, rewards and curriculum
    # ------------------------------------------------------------------

    @property
    def command(self) -> torch.Tensor:
        """[walk_mode, waist reference, base height, vx, vy, yaw rate]. (N, 5 + number of waist joints)"""
        return self._command

    @property
    def waist_command(self) -> torch.Tensor:
        return self._command[:, 1 : 1 + self._num_waist]

    @property
    def height_command(self) -> torch.Tensor:
        return self._command[:, 1 + self._num_waist : 2 + self._num_waist]

    @property
    def velocity_command(self) -> torch.Tensor:
        return self._command[:, 2 + self._num_waist :]

    @property
    def walk_mode(self) -> torch.Tensor:
        return self._walk_mode

    @property
    def sol_vx(self) -> torch.Tensor:
        return self._sol_vx

    @property
    def sol_vy(self) -> torch.Tensor:
        return self._sol_vy

    @property
    def sol_yaw(self) -> torch.Tensor:
        return self._sol_yaw

    @property
    def sol_height(self) -> torch.Tensor:
        return self._sol_height

    @property
    def sol_waist_joints(self) -> torch.Tensor:
        return self._sol_waist_joints

    @property
    def sol_arm_joints(self) -> torch.Tensor:
        return self._sol_arm_joints

    @property
    def target_vx(self) -> torch.Tensor:
        return self._target_vx

    @property
    def target_vy(self) -> torch.Tensor:
        return self._target_vy

    @property
    def target_yaw(self) -> torch.Tensor:
        return self._target_yaw

    @property
    def force_per_point(self) -> torch.Tensor:
        return self._force_per_point

    @property
    def torque_per_point(self) -> torch.Tensor:
        return self._torque_per_point

    @property
    def stiffness_per_group(self) -> torch.Tensor:
        return self._stiffness_per_group

    @property
    def active_mask(self) -> torch.Tensor:
        return self._active_mask

    def frame_index(self, env_ids: torch.Tensor | slice = slice(None)) -> torch.Tensor:
        """Frame of the trajectory each environment is at."""
        fi = self.step_count[env_ids] - self._frame_base[env_ids]
        return fi.clamp(max=self.data.episode_length - 1)

    # ------------------------------------------------------------------
    # Playback
    # ------------------------------------------------------------------

    def _sample_velocity_box(self, n: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample ``n`` velocity commands from two regions.

        With probability ``stand_command_ratio`` the command is uniform inside the small box
        of the stand thresholds, otherwise uniform in the full range outside that box
        (rejection sampling). Whether the robot is finally asked to stand or walk is decided
        from the target velocity, which also contains the compliant velocity of the dataset.
        """
        rx = self.cfg.velocity_ranges.lin_vel_x
        ry = self.cfg.velocity_ranges.lin_vel_y
        ra = self.cfg.velocity_ranges.ang_vel_z
        tx = self.cfg.lin_vel_x_thresh
        ty = self.cfg.lin_vel_y_thresh
        ta = self.cfg.ang_vel_yaw_thresh
        p_small = self.cfg.stand_command_ratio

        is_small_cmd_vel = torch.rand(n, device=device) < p_small

        vx_in = (torch.rand(n, device=device) * 2.0 - 1.0) * tx
        vy_in = (torch.rand(n, device=device) * 2.0 - 1.0) * ty
        yaw_in = (torch.rand(n, device=device) * 2.0 - 1.0) * ta

        vx_out = torch.rand(n, device=device) * (rx[1] - rx[0]) + rx[0]
        vy_out = torch.rand(n, device=device) * (ry[1] - ry[0]) + ry[0]
        yaw_out = torch.rand(n, device=device) * (ra[1] - ra[0]) + ra[0]
        for _ in range(5):
            in_small = (vx_out.abs() <= tx) & (vy_out.abs() <= ty) & (yaw_out.abs() <= ta)
            if not in_small.any():
                break
            nb = int(in_small.sum().item())
            vx_out[in_small] = torch.rand(nb, device=device) * (rx[1] - rx[0]) + rx[0]
            vy_out[in_small] = torch.rand(nb, device=device) * (ry[1] - ry[0]) + ry[0]
            yaw_out[in_small] = torch.rand(nb, device=device) * (ra[1] - ra[0]) + ra[0]

        vx = torch.where(is_small_cmd_vel, vx_in, vx_out)
        vy = torch.where(is_small_cmd_vel, vy_in, vy_out)
        yaw = torch.where(is_small_cmd_vel, yaw_in, yaw_out)
        return vx, vy, yaw

    def _read_frame(self, env_ids: torch.Tensor | slice = slice(None)):
        """Read the current dataset frame of the given environments into the command state."""
        ei = self.episode_idx[env_ids]
        fi = self.frame_index(env_ids)

        d = self.data
        cmd_height = d.cmd_height[ei, fi]
        cmd_waist = d.cmd_waist_joints[ei, fi]

        sol_vx = d.sol_vx[ei, fi]
        sol_vy = d.sol_vy[ei, fi]
        sol_yaw = d.sol_yaw[ei, fi]
        sol_height = d.sol_height[ei, fi]
        sol_waist = d.sol_waist_joints[ei, fi]
        sol_arm = d.sol_arm_joints[ei, fi]

        F = d.force_per_point[ei, fi]
        tau = d.torque_per_point[ei, fi]
        stiff = d.stiffness_per_group[ei]
        am = d.active_mask[ei]

        self._target_vx[env_ids] = sol_vx + self._sampled_vx[env_ids]
        self._target_vy[env_ids] = sol_vy + self._sampled_vy[env_ids]
        self._target_yaw[env_ids] = sol_yaw + self._sampled_yaw[env_ids]
        # stand / walk label from the target velocity
        is_stance = (
            (self._target_vx[env_ids].abs() <= self.cfg.lin_vel_x_thresh)
            & (self._target_vy[env_ids].abs() <= self.cfg.lin_vel_y_thresh)
            & (self._target_yaw[env_ids].abs() <= self.cfg.ang_vel_yaw_thresh)
        )
        self._walk_mode[env_ids] = (~is_stance).float()
        # while standing the robot should hold still: zero target velocity
        self._target_vx[env_ids] *= self._walk_mode[env_ids]
        self._target_vy[env_ids] *= self._walk_mode[env_ids]
        self._target_yaw[env_ids] *= self._walk_mode[env_ids]

        w = self._num_waist
        self._command[env_ids, 0] = self._walk_mode[env_ids]
        self._command[env_ids, 1 : 1 + w] = cmd_waist
        self._command[env_ids, 1 + w] = cmd_height
        self._command[env_ids, 2 + w] = self._sampled_vx[env_ids]
        self._command[env_ids, 3 + w] = self._sampled_vy[env_ids]
        self._command[env_ids, 4 + w] = self._sampled_yaw[env_ids]
        self._sol_vx[env_ids] = sol_vx
        self._sol_vy[env_ids] = sol_vy
        self._sol_yaw[env_ids] = sol_yaw
        self._sol_height[env_ids] = sol_height
        self._sol_waist_joints[env_ids] = sol_waist
        self._sol_arm_joints[env_ids] = sol_arm
        self._force_per_point[env_ids] = F
        self._torque_per_point[env_ids] = tau
        self._stiffness_per_group[env_ids] = stiff
        self._active_mask[env_ids] = am

    def _apply_forces(self):
        """Apply the forces and couples of the current frame, rotated from the yaw frame to the world."""
        rq = self.robot.data.root_quat_w
        N = rq.shape[0]
        P = self._num_points
        yq = yaw_quat(rq)
        yq_b = yq.unsqueeze(1).expand(-1, P, -1).reshape(-1, 4)
        F_base = self._force_per_point.reshape(-1, 3)
        tau_base = self._torque_per_point.reshape(-1, 3)
        F_world = quat_apply(yq_b, F_base).reshape(N, P, 3)
        tau_world = quat_apply(yq_b, tau_base).reshape(N, P, 3)
        self.robot.set_external_force_and_torque(
            F_world,
            tau_world,
            body_ids=self._force_body_ids,
            positions=None,
            is_global=True,
        )

    @staticmethod
    def _is_rank0() -> bool:
        """True in a single-process run and on rank 0 of a distributed run."""
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank() == 0
        return True

    def _update_metrics(self):
        pass

    def _resample_command(self, env_ids: Sequence[int]):
        """Start a new episode: refresh the slots of the environments and draw their commands."""
        if len(env_ids) == 0:
            return
        ids = (
            torch.tensor(env_ids, dtype=torch.long, device=self.device)
            if not isinstance(env_ids, torch.Tensor)
            else env_ids
        )
        n = len(ids)

        if int(self.cfg.entries_per_episode) > 1:
            # environment e owns slots {e + k * num_envs}; refresh all of them now, between
            # its own episodes, so that no slot changes while it is being played
            owned = torch.cat([ids + k * self.num_envs for k in range(int(self.cfg.entries_per_episode))])
            self.data.load_stale_slots(owned)
            # switch to the next trajectory shortly before the end of the first one
            t_sw = self._entry_frames
            self._switch_step[ids] = t_sw - torch.randint(0, max(t_sw // 10, 1), (n,), device=self.device)
        else:
            self.data.load_stale_slots(ids)
            self._switch_step[ids] = _SWITCH_NEVER
        self._frame_base[ids] = 0
        self.episode_idx[ids] = ids.long()
        self.step_count[ids] = 0
        vx, vy, yaw = self._sample_velocity_box(n, self.device)
        self._sampled_vx[ids] = vx
        self._sampled_vy[ids] = vy
        self._sampled_yaw[ids] = yaw
        self._read_frame(ids)

    def _update_command(self):
        self.step_count += 1
        self._swap_step_counter += 1
        if self._swap_step_counter >= int(self.cfg.swap_interval_steps):
            self._swap_step_counter = 0
            self._do_buffer_swap()
        # Switch to the next trajectory of the episode: point the environment to its next
        # slot, restart the frame clock and draw a new velocity command. The robot state is
        # not touched, so the policy has to absorb the step in the commands.
        sw = self.step_count == self._switch_step
        if sw.any():
            sw_ids = sw.nonzero(as_tuple=False).flatten()
            self.episode_idx[sw_ids] = sw_ids + self.num_envs
            self._frame_base[sw_ids] = self._switch_step[sw_ids]
            self._switch_step[sw_ids] = _SWITCH_NEVER
            vx, vy, yaw = self._sample_velocity_box(len(sw_ids), self.device)
            self._sampled_vx[sw_ids] = vx
            self._sampled_vy[sw_ids] = vy
            self._sampled_yaw[sw_ids] = yaw
            if not self._switch_diag_printed and self._is_rank0():
                self._switch_diag_printed = True
                print(
                    f"[DatasetCommand] first trajectory switch inside an episode: "
                    f"{len(sw_ids)} env(s) at step {int(self.step_count[sw_ids[0]])}",
                    flush=True,
                )
        self._read_frame()
        self._apply_forces()

    # ------------------------------------------------------------------
    # Trajectory sampling (swap events)
    # ------------------------------------------------------------------

    def _precompute_stiffness_scores(self) -> np.ndarray:
        """Stiffness feature of every trajectory. (total_traj,) float32

        ``score = min over the loaded groups of log(linear stiffness)``. A lower score means a
        softer, harder to track contact, which is drawn more often (see
        :meth:`_do_buffer_swap`). The linear stiffness has no meaning for a pure-couple
        trajectory, so those all get the mean score of the force trajectories and are neither
        favoured nor disfavoured.

        One scan over all files, reading two small arrays per file.
        """
        import time as _t

        _t0 = _t.time()
        mf = self.data.manifest
        gidx = np.asarray(self.cfg.force_point_groups)
        score = np.empty(int(mf.total_traj), dtype=np.float32)
        n_noload = 0
        for fi, path in enumerate(mf.file_paths_abs):
            d = np.load(path)
            klin = np.asarray(d["K_robot_lin_per_group"], dtype=np.float64)
            n_f = klin.shape[0]
            if "group_active_mask" in d:
                gam = np.asarray(d["group_active_mask"], dtype=bool)
            else:
                am = np.asarray(d["active_mask"], dtype=bool)
                gam = np.stack([am[:, gidx == g].any(axis=1) for g in range(NUM_STIFFNESS_GROUPS)], axis=1)
            gs = np.log(np.clip(klin, 1e-6, None))
            s = np.where(gam, gs, np.inf).min(axis=1)
            no_load = ~gam.any(axis=1)
            if no_load.any():
                s[no_load] = gs[no_load].min(axis=1)
                n_noload += int(no_load.sum())
            off = int(mf.traj_offsets[fi])
            score[off : off + n_f] = s
        is_couple = np.asarray(mf.couple_only, dtype=bool)
        n_couple_neutral = int(is_couple.sum())
        if n_couple_neutral > 0:
            neutral = float(score[~is_couple].mean()) if (~is_couple).any() else 0.0
            score[is_couple] = neutral
        if self._is_rank0():
            qs = np.percentile(score, [10, 50, 90])
            print(
                f"[DatasetCommand] stiffness feature of {score.size} trajectories computed in "
                f"{_t.time() - _t0:.1f}s (min={score.min():.2f} p10={qs[0]:.2f} med={qs[1]:.2f} "
                f"p90={qs[2]:.2f} max={score.max():.2f}; unloaded trajectories={n_noload}; "
                f"couple trajectories set to the mean={n_couple_neutral})",
                flush=True,
            )
        return score

    def _precompute_location_scores(self) -> tuple[np.ndarray, np.ndarray]:
        """Location feature of every trajectory, and the per-trajectory active mask.

        ``feature = log(n_j)`` of the rarest loaded force point ``j`` of the trajectory, where
        ``n_j`` is the number of trajectories of the whole dataset in which point ``j`` is
        loaded. Trajectories that load a rarely loaded link (elbow, shoulder) get a small
        feature and are drawn more often.

        One scan over all files, reading ``active_mask`` of each.
        """
        import time as _t

        _t0 = _t.time()
        mf = self.data.manifest
        total = int(mf.total_traj)
        am_all = np.zeros((total, self._num_points), dtype=bool)
        for fi, path in enumerate(mf.file_paths_abs):
            d = np.load(path)
            am = np.asarray(d["active_mask"], dtype=bool)
            off = int(mf.traj_offsets[fi])
            am_all[off : off + am.shape[0]] = am
        n_j = am_all.sum(axis=0).astype(np.float64)
        n_j = np.clip(n_j, 1.0, None)
        log_nj = np.log(n_j)
        big = n_j.max() + 1.0
        masked_n = np.where(am_all, n_j[None, :], big)
        rarest = masked_n.argmin(axis=1)
        phi_loc = log_nj[rarest].astype(np.float32)
        phi_loc[~am_all.any(axis=1)] = float(np.log(n_j.max()))
        if self._is_rank0():
            n_ref = float(n_j.max())
            alpha = float(self.cfg.location_sampling_alpha)
            pairs = "  ".join(
                f"{self.cfg.force_point_names[j]}={int(n_j[j])}:{(n_ref / n_j[j]) ** alpha:.2f}"
                for j in range(self._num_points)
            )
            print(
                f"[DatasetCommand] location feature of {total} trajectories computed in "
                f"{_t.time() - _t0:.1f}s (alpha={alpha}); per link  count:weight  {pairs}",
                flush=True,
            )
        return phi_loc, am_all

    def _sampling_features(self) -> list:
        """The enabled sampling features as ``(name, feature per trajectory, coefficient)``.

        A trajectory ``i`` of the candidate set is drawn with weight
        ``exp(-sum_k coefficient_k * feature_k(i))``:

        * stiffness: ``feature = min over loaded groups of log(linear stiffness)``,
          ``coefficient = 1 / temperature``;
        * location: ``feature = log(count of the rarest loaded link)``, ``coefficient = alpha``.
        """
        feats: list = []
        if self.cfg.stiffness_sampling_enabled:
            beta = 1.0 / max(float(self.cfg.stiffness_sampling_temperature), 1e-6)
            feats.append(("stiffness", self._traj_log_stiffness_score, beta))
        if self.cfg.location_sampling_enabled and (self._traj_location_logscore is not None):
            feats.append(("location", self._traj_location_logscore, float(self.cfg.location_sampling_alpha)))
        return feats

    def _do_buffer_swap(self) -> None:
        """Swap event: draw a new batch of trajectories for all buffer slots.

        1. Pick files round robin, a fixed number per source, among the files that contain
           allowed trajectories. The allowed trajectories of the picked files are the
           candidates.
        2. Draw one trajectory per slot from the candidates, with replacement, with
           probability ``(1 - floor) * softmax(-sum_k coefficient_k * feature_k) + floor * uniform``.

        The batch is only staged here; each slot is loaded when its environment resets.
        """
        n = self.data.n

        pool = self._allowed_global_ids_pool
        assert pool is not None and pool.size > 0

        picked_files, pool_files = self._pick_files_round_robin(pool)
        candidate_gids = pool[np.isin(pool_files, picked_files)]
        if candidate_gids.size == 0:
            raise RuntimeError(
                f"swap event: no candidate trajectories in the picked files "
                f"(files={picked_files.size}, allowed trajectories={pool.size})"
            )

        m = candidate_gids.size
        feats = self._sampling_features()
        loc_on = any(name == "location" for name, _, _ in feats)
        if feats:
            logit = np.zeros(m, dtype=np.float64)
            for _name, phi, beta in feats:
                logit -= beta * phi[candidate_gids].astype(np.float64)
            logit -= logit.max()
            w = np.exp(logit)
            w_sum = w.sum()
            w = w / w_sum if w_sum > 0 else np.full(m, 1.0 / m)
            floor = float(self.cfg.sampling_uniform_floor)
            p = (1.0 - floor) * w + floor * (1.0 / m)
            p /= p.sum()
            pick = self._swap_rng.choice(m, size=n, replace=True, p=p)
        else:
            pick = self._swap_rng.integers(0, m, size=n)
        new_global_ids = candidate_gids[pick].astype(np.int64, copy=False)

        self._traj_candidate_count += np.bincount(candidate_gids, minlength=self._traj_candidate_count.size)
        self._traj_visit_count += np.bincount(new_global_ids, minlength=self._traj_visit_count.size)

        self._swap_event_count += 1
        cand_mean = float(self._traj_log_stiffness_score[candidate_gids].mean())
        drawn_mean = float(self._traj_log_stiffness_score[new_global_ids].mean())
        self.metrics["sampling_drawn_score_mean"] = torch.full(
            (self._env.num_envs,), drawn_mean, device=self.device
        )
        self.metrics["sampling_candidate_score_mean"] = torch.full(
            (self._env.num_envs,), cand_mean, device=self.device
        )
        self.metrics["sampling_candidate_pool"] = torch.full((self._env.num_envs,), float(m), device=self.device)
        drawn_couple_share = float(self._traj_is_couple[new_global_ids].mean())
        cand_couple_share = float(self._traj_is_couple[candidate_gids].mean())
        self.metrics["sampling_drawn_couple_share"] = torch.full(
            (self._env.num_envs,), drawn_couple_share, device=self.device
        )
        self.metrics["sampling_candidate_couple_share"] = torch.full(
            (self._env.num_envs,), cand_couple_share, device=self.device
        )

        if self._is_rank0() and (self._swap_event_count % 4) == 1:
            print(
                f"[DatasetCommand] swap #{self._swap_event_count}: candidates={m} drawn={n} | "
                f"stiffness feature drawn mean={drawn_mean:.3f} vs candidate mean={cand_mean:.3f} | "
                f"couple share drawn={drawn_couple_share:.3f} candidate={cand_couple_share:.3f}",
                flush=True,
            )

        if loc_on:
            drawn_mask = self._traj_active_mask[new_global_ids]
            link_share = drawn_mask.mean(axis=0)
            hottest = int(np.bincount(new_global_ids).max())
            for j in range(self._num_points):
                self.metrics[f"sampling_loc_drawn_{self.cfg.force_point_names[j]}"] = torch.full(
                    (self._env.num_envs,), float(link_share[j]), device=self.device
                )
            hand_share = float(sum(link_share[j] for j in self.cfg.hand_slots))
            self.metrics["sampling_loc_hand_share"] = torch.full(
                (self._env.num_envs,), hand_share, device=self.device
            )
            self.metrics["sampling_loc_hottest_clone"] = torch.full(
                (self._env.num_envs,), float(hottest), device=self.device
            )
            if self._is_rank0() and (self._swap_event_count % 4) == 1:
                shares = " ".join(
                    f"{self.cfg.force_point_names[j]}={float(link_share[j]):.3f}" for j in range(self._num_points)
                )
                print(
                    f"[DatasetCommand] swap #{self._swap_event_count}: share of drawn trajectories that load "
                    f"each link: {shares} | most repeated trajectory: {hottest}/{n}",
                    flush=True,
                )

        self.data.schedule_swap(new_global_ids)

        # Swap events happen at the same step on every rank, so the collective operation
        # inside save_sampling_stats is called by all ranks together.
        if self.cfg.sampling_stats_dir is not None:
            self.save_sampling_stats(str(pathlib.Path(self.cfg.sampling_stats_dir) / "sampling_stats_latest.npz"))

    def save_sampling_stats(self, path: str) -> None:
        """Write how often each trajectory was a candidate and was drawn to an ``.npz`` file.

        In a distributed run the counters are per rank, so EVERY rank must call this: the
        sum over ranks below is a collective operation, and only the file write is limited
        to rank 0. The write is atomic (temporary file, then rename).
        """
        manifest = self.data.manifest
        vc_local = self._traj_visit_count
        cc_local = self._traj_candidate_count
        dist_initialized = torch.distributed.is_available() and torch.distributed.is_initialized()
        if not dist_initialized and int(os.environ.get("WORLD_SIZE", "1")) > 1:
            # Distributed launch, but the process group does not exist yet: this is the swap
            # of the initial fill, which runs while the environment is built. The counters
            # are cumulative, so the next save includes this event.
            if os.environ.get("RANK", "0") == "0":
                print(
                    "[DatasetCommand] sampling stats not saved yet (process group not initialized)",
                    flush=True,
                )
            return
        if dist_initialized:
            stacked = torch.from_numpy(np.stack([vc_local, cc_local])).to(self.device)
            torch.distributed.all_reduce(stacked, op=torch.distributed.ReduceOp.SUM)
            if not self._is_rank0():
                return
            totals = stacked.cpu().numpy()
            vc_total, cc_total = totals[0], totals[1]
        else:
            vc_total, cc_total = vc_local, cc_local

        file_idx_per_traj = manifest.file_idx_per_traj
        file_basenames = np.array([pathlib.Path(p).name for p in manifest.file_paths_abs], dtype=object)
        fbase_per_traj = file_basenames[file_idx_per_traj]
        local_id_per_traj = np.arange(manifest.total_traj, dtype=np.int64) - manifest.traj_offsets[file_idx_per_traj]

        path = str(pathlib.Path(path))
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp_path = f"{path}.tmp.{os.getpid()}.npz"
        np.savez(
            tmp_path,
            file_basename=fbase_per_traj,
            local_id_in_file=local_id_per_traj,
            log_stiffness_score=self._traj_log_stiffness_score.astype(np.float32, copy=False),
            visit_count_rank0=vc_local,
            visit_count_total=vc_total,
            candidate_count_rank0=cc_local,
            candidate_count_total=cc_total,
            swap_event_count=np.int64(self._swap_event_count),
            manifest_total_traj=np.int64(manifest.total_traj),
            manifest_num_files=np.int64(manifest.num_files),
            stiffness_sampling_enabled=np.bool_(self.cfg.stiffness_sampling_enabled),
            softmax_T=np.float32(self.cfg.stiffness_sampling_temperature),
            uniform_floor=np.float32(self.cfg.sampling_uniform_floor),
        )
        os.replace(tmp_path, path)
        n_visited = int((vc_total > 0).sum())
        print(
            f"[DatasetCommand] sampling stats saved: {manifest.total_traj} trajectories "
            f"({n_visited} drawn at least once, {100.0 * n_visited / manifest.total_traj:.1f}%, "
            f"swap events={self._swap_event_count}) -> {path}",
            flush=True,
        )

    def _pick_files_round_robin(self, pool: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pick the files of a swap event, ``swap_files_per_source`` from each source.

        The eligible files (those that contain allowed trajectories) are split into force
        files and couple files, and each source has its own shuffled queue. A source with a
        zero quota or no eligible file is skipped.

        Returns the picked file indices and the file index of every trajectory of ``pool``.
        """
        pool_files = self.data.manifest.file_idx_per_traj[pool]
        unique_eligible_files = np.unique(pool_files)

        quotas = self.cfg.swap_files_per_source
        is_couple_file = self._file_is_couple[unique_eligible_files]
        sources = (
            ("force", unique_eligible_files[~is_couple_file], int(quotas[0])),
            ("couple", unique_eligible_files[is_couple_file], int(quotas[1])),
        )
        picked_parts: list[np.ndarray] = []
        for name, eligible, quota in sources:
            if quota <= 0 or eligible.size == 0:
                continue
            picked_parts.append(self._rr_dequeue(name, eligible, min(quota, eligible.size)))
        if not picked_parts:
            raise RuntimeError(
                f"swap event picked no files (quotas={quotas}, eligible force files="
                f"{int((~is_couple_file).sum())}, couple files={int(is_couple_file.sum())})"
            )
        return np.concatenate(picked_parts), pool_files

    def _rr_dequeue(self, name: str, eligible_files: np.ndarray, k: int) -> np.ndarray:
        """Take ``k`` files from the queue of a source.

        When the queue runs short, a fresh shuffle of the eligible files is appended (without
        the files still in the queue), so every file is used once before any file repeats.
        """
        q = self._swap_files_pools.get(name)
        if q is None or q.size < k:
            new_shuffle = eligible_files.copy()
            self._swap_rng.shuffle(new_shuffle)
            if q is None:
                q = new_shuffle
            else:
                keep = ~np.isin(new_shuffle, q)
                q = np.concatenate([q, new_shuffle[keep]])
            if self._is_rank0():
                print(
                    f"[DatasetCommand] {name} file queue refilled: {eligible_files.size} eligible files "
                    f"(all used once in about {max(1, eligible_files.size // max(k, 1))} swap events)"
                )
        picked = q[:k].copy()
        self._swap_files_pools[name] = q[k:]
        return picked

    # ------------------------------------------------------------------
    # Debug visualization
    # ------------------------------------------------------------------

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if self.height_plane_visualizer is None:
                plane_cfg = VisualizationMarkersCfg(
                    prim_path="/Visuals/Command/base_height",
                    markers={
                        "target_plane": sim_utils.CuboidCfg(
                            size=(0.5, 0.5, 0.01),
                            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0), opacity=0.5),
                        ),
                        "actual_plane": sim_utils.CuboidCfg(
                            size=(0.5, 0.5, 0.01),
                            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0), opacity=0.5),
                        ),
                    },
                )
                self.height_plane_visualizer = VisualizationMarkers(plane_cfg)
            if self.goal_vel_visualizer is None:
                goal_cfg = RED_ARROW_X_MARKER_CFG.replace(prim_path="/Visuals/Command/velocity_goal")
                goal_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)
                self.goal_vel_visualizer = VisualizationMarkers(goal_cfg)
            if self.current_vel_visualizer is None:
                current_cfg = GREEN_ARROW_X_MARKER_CFG.replace(prim_path="/Visuals/Command/velocity_current")
                current_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)
                self.current_vel_visualizer = VisualizationMarkers(current_cfg)
            self.height_plane_visualizer.set_visibility(True)
            self.goal_vel_visualizer.set_visibility(True)
            self.current_vel_visualizer.set_visibility(True)
        else:
            for vis in (self.height_plane_visualizer, self.goal_vel_visualizer, self.current_vel_visualizer):
                if vis is not None:
                    vis.set_visibility(False)

    def _resolve_xy_velocity_to_arrow(self, xy_velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        default_scale = self.goal_vel_visualizer.cfg.markers["arrow"].scale
        default_scale_t = torch.tensor(default_scale, device=self.device, dtype=torch.float32)
        arrow_scale = default_scale_t.unsqueeze(0).expand(xy_velocity.shape[0], -1).clone()
        arrow_scale[:, 0] = arrow_scale[:, 0] * (torch.linalg.norm(xy_velocity, dim=1) * 3.0).clamp(min=1e-3)
        heading_angle = torch.atan2(xy_velocity[:, 1], xy_velocity[:, 0])
        zeros = torch.zeros_like(heading_angle)
        arrow_quat = quat_from_euler_xyz(zeros, zeros, heading_angle)
        base_quat_w = self.robot.data.root_quat_w
        arrow_quat = quat_mul(base_quat_w, arrow_quat)
        return arrow_scale, arrow_quat

    def _debug_vis_callback(self, event):
        """Draw the commanded / actual base height and velocity, and the external loads.

        Forces are drawn as yellow lines and couples as purple lines, from the centre of mass
        of the loaded link.
        """
        if not self.robot.is_initialized:
            return
        n = self.num_envs
        P = self._num_points
        root_pos_w = self.robot.data.root_pos_w.clone()
        if self.height_plane_visualizer is not None:
            cmd_height = self.height_command[:, 0]
            target_plane_positions = root_pos_w.clone()
            target_plane_positions[:, 2] = cmd_height
            actual_plane_positions = root_pos_w.clone()
            actual_plane_positions[:, 2] = root_pos_w[:, 2]
            all_positions = torch.cat([target_plane_positions, actual_plane_positions], dim=0)
            identity_quat = torch.zeros(n, 4, device=self.device)
            identity_quat[:, 0] = 1.0
            all_orientations = torch.cat([identity_quat, identity_quat], dim=0)
            marker_indices = torch.cat(
                [
                    torch.zeros(n, dtype=torch.long, device=self.device),
                    torch.ones(n, dtype=torch.long, device=self.device),
                ],
                dim=0,
            )
            self.height_plane_visualizer.visualize(
                translations=all_positions,
                orientations=all_orientations,
                marker_indices=marker_indices,
            )
        if self.goal_vel_visualizer is not None and self.current_vel_visualizer is not None:
            base_pos_w = root_pos_w.clone()
            base_pos_w[:, 2] += 0.5
            vel_des_xy = self.velocity_command[:, 0:2]
            vel_actual_xy = self.robot.data.root_lin_vel_b[:, :2]
            vel_des_arrow_scale, vel_des_arrow_quat = self._resolve_xy_velocity_to_arrow(vel_des_xy)
            vel_arrow_scale, vel_arrow_quat = self._resolve_xy_velocity_to_arrow(vel_actual_xy)
            self.goal_vel_visualizer.visualize(base_pos_w, vel_des_arrow_quat, vel_des_arrow_scale)
            self.current_vel_visualizer.visualize(base_pos_w, vel_arrow_quat, vel_arrow_scale)
        draw = _get_debug_draw_interface()
        if draw is None:
            return
        rq = self.robot.data.root_quat_w
        N = rq.shape[0]
        yq = yaw_quat(rq)
        yq_b = yq.unsqueeze(1).expand(-1, P, -1).reshape(-1, 4)
        F_w = quat_apply(yq_b, self._force_per_point.reshape(-1, 3)).reshape(N, P, 3)
        tau_w = quat_apply(yq_b, self._torque_per_point.reshape(-1, 3)).reshape(N, P, 3)
        coms_w = torch.stack([self.robot.data.body_com_pos_w[:, bid, :] for bid in self._force_body_ids], dim=1)
        eps = 1.0e-6
        sf = self.cfg.force_line_scale
        st = self.cfg.torque_line_scale
        th = self.cfg.wrench_line_thickness

        def _segment(com: torch.Tensor, w: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
            wn = w.norm(dim=-1, keepdim=True).clamp(min=eps)
            wdir = w / wn
            seg_len = w.norm(dim=-1, keepdim=True) * scale
            return com, com + seg_len * wdir

        starts: list[torch.Tensor] = []
        ends: list[torch.Tensor] = []
        colors: list[list[float]] = []
        yellow = [1.0, 1.0, 0.0, 1.0]
        purple = [0.58, 0.0, 0.83, 1.0]
        for j in range(P):
            s_f, e_f = _segment(coms_w[:, j, :], F_w[:, j, :], sf)
            s_t, e_t = _segment(coms_w[:, j, :], tau_w[:, j, :], st)
            starts.append(s_f)
            ends.append(e_f)
            colors += [yellow] * N
            starts.append(s_t)
            ends.append(e_t)
            colors += [purple] * N
        start_all = torch.cat(starts, dim=0)
        end_all = torch.cat(ends, dim=0)
        thicknesses = [th] * (start_all.shape[0])
        draw.clear_lines()
        draw.draw_lines(start_all.cpu().tolist(), end_all.cpu().tolist(), colors, thicknesses)


@configclass
class DatasetCommandCfg(CommandTermCfg):
    """Configuration of :class:`DatasetCommand`."""

    class_type: type = DatasetCommand

    asset_name: str = "robot"

    dataset_dirs: list[str] = MISSING
    """Dataset directories, each with a ``manifest.npz``."""

    # ---- robot (filled from the robot specification) ----
    arm_joint_names: list[str] = MISSING
    """Arm joints in policy order (left arm, then right arm)."""
    waist_joint_names: list[str] = MISSING
    """Waist joints in policy order."""
    force_point_names: list[str] = MISSING
    """Names of the force points, in the order of the dataset arrays."""
    force_point_links: list[str] = MISSING
    """Robot link of each force point."""
    force_point_groups: list[int] = MISSING
    """Stiffness group of each force point: 0 left arm, 1 right arm, 2 torso."""
    hand_slots: list[int] = MISSING
    """Indices of the two hand force points (used for a logged statistic only)."""

    # ---- commands ----
    velocity_ranges: VelocityRanges = VelocityRanges()

    stand_command_ratio: float = 0.4
    """Probability that a sampled velocity command lies inside the stand thresholds."""

    lin_vel_x_thresh: float = 0.1
    lin_vel_y_thresh: float = 0.1
    ang_vel_yaw_thresh: float = 0.1
    """The robot is asked to stand when all three components of the target velocity
    (sampled command + compliant velocity) are within these thresholds, and to walk otherwise."""

    entries_per_episode: int = 2
    """Trajectories played back to back in one episode. With 2, environment ``e`` owns buffer
    slots ``e`` and ``e + num_envs``; shortly before the first trajectory ends it switches to
    the second one and draws a new velocity command. ``active_buffer_size`` must equal
    ``entries_per_episode * num_envs`` and the episode length must cover all entries."""

    # ---- load curriculum ----
    force_peak_bin_edges: tuple[float, ...] = MISSING
    """Bin edges [N] over the peak force of a force trajectory (max over time of the summed force magnitude)."""
    force_peak_min_bin: int = 0
    force_peak_max_bin: int = 0
    """Force bins ``[min_bin, max_bin]`` are open. The curriculum raises ``max_bin``; a value
    beyond the last bin opens all bins."""

    couple_peak_bin_edges: tuple[float, ...] = MISSING
    """Bin edges [N m] over the peak couple of a pure-couple trajectory."""
    couple_peak_min_bin: int = 0
    couple_peak_max_bin: int = 0
    """Couple bins ``[min_bin, max_bin]`` are open; advanced together with the force bins."""

    load_curriculum_cooldown: int = 5000
    """Minimum number of environment steps between two advances of the curriculum."""

    # ---- active buffer and swap events ----
    active_buffer_size: int = MISSING
    """Trajectories on the GPU. Must be ``entries_per_episode * num_envs``."""

    swap_interval_steps: int = 3200
    """Environment steps between two swap events."""

    swap_files_per_source: tuple[int, int] = MISSING
    """``(force files, couple files)`` picked per swap event."""

    file_cache_capacity: int | None = None
    """Trajectory files kept in host memory (least recently used are dropped). ``None`` keeps all."""
    file_cache_prewarm: bool = False
    """Load all files at start-up. Only for small datasets."""

    # ---- trajectory sampling ----
    stiffness_sampling_enabled: bool = True
    """Draw soft (low linear stiffness) trajectories more often."""
    stiffness_sampling_temperature: float = 3.0
    """Temperature of the stiffness feature. Smaller means a stronger preference for soft trajectories."""

    location_sampling_enabled: bool = True
    """Draw trajectories that load a rarely loaded link more often."""
    location_sampling_alpha: float = 0.5
    """Exponent of the inverse link frequency: 1 is full inverse-frequency weighting, 0.5 its square root."""

    sampling_uniform_floor: float = 0.1
    """Share of the draw probability that is uniform over the candidates, so that no trajectory is starved."""

    sampling_stats_dir: str | None = None
    """Directory for ``sampling_stats_latest.npz``, rewritten at every swap event. ``None`` disables it."""

    # ---- debug visualization ----
    force_line_scale: float = 0.01
    torque_line_scale: float = 0.05
    wrench_line_thickness: float = 5.0


class ArmReferenceCommand(CommandTerm):
    """Reference arm joint positions of the frame the dataset command is playing. (N, number of arm joints)"""

    cfg: "ArmReferenceCommandCfg"

    def __init__(self, cfg: "ArmReferenceCommandCfg", env: "ManagerBasedRLEnv"):
        super().__init__(cfg, env)
        self._main_cmd_name = cfg.main_command_name
        self._ref = torch.zeros(self.num_envs, int(cfg.num_arm_joints), device=self.device)

    def _get_main(self) -> DatasetCommand:
        return self._env.command_manager.get_term(self._main_cmd_name)

    @property
    def command(self) -> torch.Tensor:
        return self._ref

    def _update_metrics(self):
        pass

    def _resample_command(self, env_ids: Sequence[int]):
        if len(env_ids) == 0:
            return
        ids = (
            torch.tensor(env_ids, dtype=torch.long, device=self.device)
            if not isinstance(env_ids, torch.Tensor)
            else env_ids
        )
        main = self._get_main()
        ei = main.episode_idx[ids]
        fi = main.frame_index(ids)
        self._ref[ids] = main.data.cmd_arm_joints[ei, fi]

    def _update_command(self):
        main = self._get_main()
        ei = main.episode_idx
        fi = main.frame_index()
        self._ref[:] = main.data.cmd_arm_joints[ei, fi]

    def _set_debug_vis_impl(self, debug_vis: bool):
        pass

    def _debug_vis_callback(self, event):
        pass


@configclass
class ArmReferenceCommandCfg(CommandTermCfg):
    """Configuration of :class:`ArmReferenceCommand`."""

    class_type: type = ArmReferenceCommand

    main_command_name: str = MISSING
    """Name of the :class:`DatasetCommand` term. It must be declared before this term."""

    num_arm_joints: int = MISSING
    """Number of arm joints of the robot."""
