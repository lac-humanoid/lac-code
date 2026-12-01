"""Curriculum terms of the LAC task.

The dataset trajectories are sorted into bins by the peak of the external load: one ladder of
bins for force trajectories and one for pure-couple trajectories. Training starts with the
lowest bin of each ladder and opens the next bin of both ladders whenever the policy tracks
its targets well enough.
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import TerrainImporter

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def terrain_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Move environments between terrain tiles by the distance walked versus the target velocity.

    An environment moves up when the robot walked more than half a tile, and down when it
    walked less than half of the distance its target velocity asks for.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    terrain: TerrainImporter = env.scene.terrain
    term = env.command_manager.get_term(command_name)
    cmd_xy = torch.stack([term.target_vx, term.target_vy], dim=1)
    distance = torch.norm(asset.data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)
    move_up = distance > terrain.cfg.terrain_generator.size[0] / 2
    move_down = distance < torch.norm(cmd_xy[env_ids], dim=1) * env.max_episode_length_s * 0.5
    move_down *= ~move_up
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())


def load_peak_bins(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    command_name: str,
    reward_lin_x: str,
    reward_lin_y: str,
    reward_ang: str,
    reward_arm_joints: list[str],
    xy_reward_ratio: float = 0.85,
    ang_reward_ratio: float = 0.7,
    arm_reward_ratio: float = 0.7,
) -> torch.Tensor:
    """Open the next force bin and the next couple bin when the tracking rewards pass their thresholds.

    The check runs once every ``max_episode_length`` environment steps, on the environments
    that are being reset at that step. Each of the velocity-tracking rewards and the sum of
    the arm-tracking rewards must exceed the given ratio of its weight, and at least
    ``load_curriculum_cooldown`` steps must have passed since the last advance. Each ladder
    advances only if the dataset contains trajectories of that kind. Bins are never closed
    again. Returns the highest open force bin.
    """
    term = env.command_manager.get_term(command_name)
    nbin_f = len(term.cfg.force_peak_bin_edges) - 1
    nbin_c = len(term.cfg.couple_peak_bin_edges) - 1

    rx = env.reward_manager.get_term_cfg(reward_lin_x)
    ry = env.reward_manager.get_term_cfg(reward_lin_y)
    ra = env.reward_manager.get_term_cfg(reward_ang)
    arm_weights = sum(env.reward_manager.get_term_cfg(n).weight for n in reward_arm_joints)

    mx = torch.mean(env.reward_manager._episode_sums[reward_lin_x][env_ids]) / env.max_episode_length_s
    my = torch.mean(env.reward_manager._episode_sums[reward_lin_y][env_ids]) / env.max_episode_length_s
    mz = torch.mean(env.reward_manager._episode_sums[reward_ang][env_ids]) / env.max_episode_length_s
    mu = sum(
        torch.mean(env.reward_manager._episode_sums[n][env_ids]) / env.max_episode_length_s
        for n in reward_arm_joints
    )

    if env.common_step_counter % env.max_episode_length == 0:
        cooldown = term.cfg.load_curriculum_cooldown
        steps_since = env.common_step_counter - term.last_curriculum_advance_step

        ok = (
            steps_since >= cooldown
            and float(mx) > rx.weight * xy_reward_ratio
            and float(my) > ry.weight * xy_reward_ratio
            and float(mz) > ra.weight * ang_reward_ratio
            and float(mu) > arm_weights * arm_reward_ratio
        )
        if ok:
            if term.num_force_trajectories > 0:
                term.cfg.force_peak_max_bin = min(int(term.cfg.force_peak_max_bin) + 1, nbin_f - 1)
            if term.num_couple_trajectories > 0:
                term.cfg.couple_peak_max_bin = min(int(term.cfg.couple_peak_max_bin) + 1, nbin_c - 1)
            term.rebuild_allowed_pool()
            term.last_curriculum_advance_step = env.common_step_counter

    return torch.tensor(float(term.cfg.force_peak_max_bin), device=env.device)


def couple_peak_max_bin(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    command_name: str,
) -> torch.Tensor:
    """Highest open couple bin (reported for logging; changes nothing)."""
    term = env.command_manager.get_term(command_name)
    return torch.tensor(float(term.cfg.couple_peak_max_bin), device=env.device)
